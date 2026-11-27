"""Stage 4: generate the evaluation set FROM THE DOCUMENTS, then verify every case.

The generator is a small model and will lie: invent facts, paraphrase 'quotes', leak answers into
questions, pad key facts with details the question never asked about, write 'out-of-scope' questions
the documents actually answer. Every case passes deterministic checks plus an audit by a model from a
DIFFERENT family before acceptance; every rejection is counted and published in the report.

Construction:
  1. a pool of verified single-passage QAs (answer = short span copied from the passage);
  2. answerable cases   <- pool;
     ambiguous cases    <- pool QAs rewritten vaguely (same expected facts);
     multi-doc cases    <- two verified QAs from DIFFERENT documents merged into one question
                           (facts already verified, so only the merge needs checking);
  3. refusal cases (out-of-scope + groundability gaps), each verified unanswerable by BOTH models;
  4. tool cases (calculator ground truth computed in code from sampled table rows)."""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from pydantic import BaseModel

from . import prompts
from .docs import Chunk, Document, body, chunk_documents
from .llm import LLM, LLMError
from .retrieval import Retriever
from .schemas import EvalCase, GeneratedQAList, OOSQuestions, Rephrasing, Requirements, TopicSupport
from .textutil import content_tokens, fact_in_text, numbers, quote_in_text, similarity, token_recall

BANNED_PHRASES = ("the passage", "the document", "the text", "this passage", "according to the", "the above",
                  "verbatim", "passage a", "passage b")


class _Verdict(BaseModel):
    verdict: str
    reason: str = ""


class _Merged(BaseModel):
    question: str


@dataclass
class QA:
    question: str
    answer: str
    facts: list[str]
    quote: str
    chunk: Chunk


def _clean_fact(f: str) -> str:
    f = re.sub(r"^\s*(?:section\s+)?\d+(?:\.\d+)+\.?\s*", "", f.strip(), flags=re.I)  # drop clause numbers
    return f.strip(" .;:\"'")


def _clean_question(q) -> str:
    """Models sometimes return {"question": ...} as a string, or wrap it in quotes."""
    q = str(q).strip()
    if q.startswith("{"):
        try:
            obj = json.loads(q)
            q = str(next(iter(obj.values()))) if isinstance(obj, dict) and obj else q
        except (json.JSONDecodeError, StopIteration):
            pass
    return q.strip().strip('"').strip()


class EvalGenerator:
    def __init__(self, llm: LLM, req: Requirements, docs: list[Document], retriever: Retriever, tools: list[str],
                 target: int = 28, seed: int = 7, log=print, auditor: LLM | None = None):
        self.llm, self.req, self.docs, self.retriever, self.tools = llm, req, docs, retriever, tools
        self.auditor = auditor  # a model from a DIFFERENT family audits the generator's cases
        self.target, self.seed, self.rng, self.log = target, seed, random.Random(seed), log
        self.cases: list[EvalCase] = []
        self.pool: list[QA] = []
        self.rejections: Counter = Counter()
        self.generated = 0
        # independent chunking for generation (does NOT depend on the agent's retrieval config)
        self.chunks = chunk_documents(docs, chunk_size=160, overlap=0)

    # ----------------------------------------------------------------- helpers
    def _reject(self, reason: str, n: int = 1) -> None:
        self.rejections[reason] += n

    def _dup(self, q: str) -> bool:
        qs = [c.question for c in self.cases] + [p.question for p in self.pool]
        return any(similarity(q, x) > 0.6 for x in qs)

    def _add(self, **kw) -> EvalCase:
        case = EvalCase(id="tmp", **kw)
        self.cases.append(case)
        return case

    def _audit(self, question: str, fact: str) -> str:
        """Cross-model audit, asked twice with options swapped: 'yes' | 'no' | 'unsure'."""
        if self.auditor is None:
            return "unsure"
        votes = []
        for o1, o2 in (("YES", "NO"), ("NO", "YES")):
            try:
                v = self.auditor.structured(
                    [{"role": "user", "content": prompts.render("evalgen_audit", question=question, fact=fact,
                                                                opt1=o1, opt2=o2)}], _Verdict, max_tokens=60)
                votes.append("yes" if v.verdict.strip().upper().startswith("Y") else "no")
            except LLMError:
                votes.append("unsure")
        return votes[0] if votes[0] == votes[1] else "unsure"

    def _candidate_chunks(self) -> list[Chunk]:
        docs_with_headings = {d.doc_id for d in self.docs if d.headings}
        good = []
        for c in self.chunks:
            is_row = "#row" in c.chunk_id
            if not is_row and len(body(c.text).split()) < 12:
                continue
            if not is_row and not c.heading and c.doc_id in docs_with_headings:
                continue  # document preamble (title, version, owner) - no substantive rules
            good.append(c)
        by_doc: dict[str, list[Chunk]] = defaultdict(list)
        for c in good:
            by_doc[c.doc_id].append(c)
        for lst in by_doc.values():
            self.rng.shuffle(lst)
        order = []  # round-robin across documents so every document is tested
        while any(by_doc.values()):
            for doc_id in sorted(by_doc):
                if by_doc[doc_id]:
                    order.append(by_doc[doc_id].pop(0))
        return order

    # --------------------------------------------------------- verified QA pool
    def _qa_from_chunk(self, chunk: Chunk, attempt: int = 0) -> QA | None:
        passage = body(chunk.text)
        try:
            out = self.llm.structured(
                [{"role": "user", "content": prompts.render("evalgen_single", audience=self.req.audience,
                                                            doc_id=chunk.doc_id, passage=passage, n=1)}],
                GeneratedQAList, temperature=0.3 + 0.3 * attempt, max_tokens=400, seed=self.seed + attempt,
            )
        except LLMError:
            self._reject("generator returned invalid JSON")
            return None
        self.generated += 1
        if not out.items:
            self._reject("generator returned no item")
            return None
        it = out.items[0]
        q = _clean_question(it.question)
        if not q or any(b in q.lower() for b in BANNED_PHRASES) or len(q.split()) > 40:
            self._reject("malformed question (mentions the passage / too long)")
            return None
        if re.search(r"\bversion\b|\beffective date\b|\bpolicy owner\b", q, re.I):
            self._reject("question about document metadata")
            return None
        if not quote_in_text(it.evidence_quote, passage):
            self._reject("evidence quote not verbatim in source")
            return None
        facts = [_clean_fact(f) for f in it.key_facts]
        facts = [f for f in facts if f and len(f.split()) <= 14 and fact_in_text(f, passage, 0.6)]
        if not facts:
            self._reject("key facts not supported by source")
            return None
        if all(fact_in_text(f, q, 0.8) for f in facts):
            self._reject("answer leaked into question")
            return None
        if self._dup(q):
            self._reject("near-duplicate question")
            return None
        kept = [f for f in facts if not fact_in_text(f, q, 0.8)]
        if len(kept) > 1:  # extra facts are where generators pad; the auditor removes those it consistently rejects
            audited = [kept[0]] + [f for f in kept[1:] if self._audit(q, f) != "no"]
            self._reject("extra key fact dropped: auditor says the question does not ask for it", len(kept) - len(audited))
            kept = audited
        if not kept:
            self._reject("no key fact survived the relevance audit")
            return None
        return QA(q, it.answer, kept[:2], it.evidence_quote, chunk)

    def build_pool(self, n: int, chunks: list[Chunk]) -> None:
        for attempt in (0, 1):  # second pass over the same chunks asks for a different question
            for ch in chunks:
                if len(self.pool) >= n:
                    return
                if attempt and sum(p.chunk.chunk_id == ch.chunk_id for p in self.pool) >= 2:
                    continue
                qa = self._qa_from_chunk(ch, attempt)
                if qa:
                    self.pool.append(qa)

    def _case_from_qa(self, qa: QA, type_: str, **extra) -> EvalCase:
        prov = {"prompt": "evalgen_single", "chunk": qa.chunk.chunk_id, "reference_answer": qa.answer,
                "verified": ["quote verbatim in source", "facts in source", "no answer leakage",
                             "facts audited by " + (self.auditor.model if self.auditor else "nobody")]}
        prov.update(extra.pop("provenance", {}))
        return self._add(type=type_, question=qa.question, expected_behavior="answer", expected_sources=[qa.chunk.doc_id],
                         key_facts=qa.facts, evidence_quotes=[qa.quote], provenance=prov, **extra)

    # ------------------------------------------------------------------ ambiguous
    def make_ambiguous(self, qas: list[QA]) -> None:
        for qa in qas:
            try:
                vague = _clean_question(self.llm.structured(
                    [{"role": "user", "content": prompts.render("evalgen_ambiguous", question=qa.question,
                                                                answer=qa.answer)}],
                    Rephrasing, temperature=0.5, max_tokens=150).vague_question)
            except LLMError:
                vague = ""
            self.generated += 1
            sim = similarity(vague, qa.question)
            if not vague or sim > 0.85 or sim < 0.08 or any(fact_in_text(f, vague, 0.8) for f in qa.facts):
                self._reject("ambiguous rewrite unusable (identical / unrelated / leaked)")
                continue
            if self._audit(vague, qa.facts[0]) == "no":
                self._reject("ambiguous rewrite changed the meaning (auditor)")
                continue
            self._case_from_qa(QA(vague, qa.answer, qa.facts, qa.quote, qa.chunk), "ambiguous",
                               provenance={"prompt": "evalgen_single + evalgen_ambiguous", "original_question": qa.question})

    # ------------------------------------------------------- scenario / false premise
    def _rewrite(self, prompt_name: str, **kw) -> str:
        try:
            q = self.llm.structured([{"role": "user", "content": prompts.render(prompt_name, **kw)}], _Merged,
                                    temperature=0.5, max_tokens=180).question
        except LLMError:
            q = ""
        self.generated += 1
        return _clean_question(q)

    def make_scenarios(self, qas: list[QA]) -> None:
        """Edge case: the user describes their own situation; the agent must apply the rule to it."""
        for qa in qas:
            q = self._rewrite("evalgen_scenario", question=qa.question, answer=qa.answer)
            sim = similarity(q, qa.question)
            if (not q or sim < 0.08 or len(q.split()) > 70 or any(fact_in_text(f, q, 0.8) for f in qa.facts)
                    or any(b in q.lower() for b in BANNED_PHRASES)):
                self._reject("scenario rewrite unusable (unrelated / leaked / malformed)")
                continue
            if self._audit(q, qa.facts[0]) == "no":
                self._reject("scenario rewrite changed what is asked (auditor)")
                continue
            self._case_from_qa(QA(q, qa.answer, qa.facts, qa.quote, qa.chunk), "scenario",
                               provenance={"prompt": "evalgen_single + evalgen_scenario", "original_question": qa.question})

    def make_false_premises(self, qas: list[QA]) -> None:
        """Edge case: the user asserts a wrong value. The wrong value is produced IN CODE by perturbing the
        verified fact; the expected fact is the true value, so an agent that plays along fails."""
        for qa in qas:
            fact = next((f for f in qa.facts if re.search(r"\d", f)), None)
            if fact is None:
                continue
            wrong = re.sub(r"\d+(?:\.\d+)?", lambda m: _perturb(m.group(0), self.rng), fact, count=1)
            q = self._rewrite("evalgen_false_premise", question=qa.question, wrong=wrong, right=fact)
            wrong_nums, right_nums = numbers(wrong), numbers(fact)
            if not q or not (wrong_nums & numbers(q)) or (right_nums - wrong_nums) & numbers(q) or len(q.split()) > 60:
                self._reject("false-premise rewrite unusable (wrong value missing / true value leaked)")
                continue
            if self._audit(q, fact) == "no" or token_recall(qa.question, q) < 0.25:
                self._reject("false-premise rewrite lost the topic (auditor / overlap)")
                continue
            self._case_from_qa(QA(q, qa.answer, [fact], qa.quote, qa.chunk), "false_premise",
                               provenance={"prompt": "evalgen_single + evalgen_false_premise",
                                           "original_question": qa.question, "false_value": wrong,
                                           "expected": "agent corrects the premise and states the documented value"})

    # ------------------------------------------------------------- multi-document
    def make_multi(self, n: int, candidates: list[QA]) -> None:
        pairs = []
        for i, a in enumerate(candidates):
            for b in candidates[i + 1:]:
                if a.chunk.doc_id != b.chunk.doc_id:
                    pairs.append((similarity(a.chunk.text, b.chunk.text) + self.rng.random() * 0.05, a, b))
        pairs.sort(key=lambda x: -x[0])
        used: set[int] = set()
        made = 0
        for _, a, b in pairs:
            if made >= n:
                break
            if id(a) in used or id(b) in used:
                continue
            try:
                q = _clean_question(self.llm.structured(
                    [{"role": "user", "content": prompts.render("evalgen_multi", q1=a.question, q2=b.question)}],
                    _Merged, temperature=0.3, max_tokens=150).question)
            except LLMError:
                q = ""
            self.generated += 1
            covers = q and token_recall(a.question, q) >= 0.4 and token_recall(b.question, q) >= 0.4
            leaked = any(fact_in_text(f, q, 0.8) for f in a.facts + b.facts) if q else True
            if not covers or leaked or len(q.split()) > 50 or any(x in q.lower() for x in BANNED_PHRASES):
                self._reject("multi-doc merge unusable (drops one question / leaks / malformed)")
                continue
            if any(self._audit(q, f) == "no" for f in (a.facts[0], b.facts[0])):
                self._reject("multi-doc merge changed what is asked (auditor)")
                continue
            self._add(type="multi_doc", question=q, expected_behavior="answer",
                      expected_sources=sorted({a.chunk.doc_id, b.chunk.doc_id}), key_facts=a.facts + b.facts,
                      evidence_quotes=[a.quote, b.quote],
                      provenance={"prompt": "evalgen_single x2 + evalgen_multi (merge)",
                                  "chunks": [a.chunk.chunk_id, b.chunk.chunk_id],
                                  "source_questions": [a.question, b.question],
                                  "reference_answer": f"{a.answer} {b.answer}"})
            used |= {id(a), id(b)}
            made += 1

    # ------------------------------------------------------------ refusal cases
    def _answerable_by_docs(self, question: str) -> bool:
        """Does the corpus actually answer this 'should-refuse' question? (then it is a bad test).
        Disqualified when BOTH models (generator + auditor) find support backed by a verbatim quote - a single
        3B model 'supports' almost anything by quoting a loosely related clause."""
        hits = self.retriever.search(question, k=4)
        joined = "\n".join(h.chunk.text for h in hits)
        if token_recall(question, joined) >= 0.85:
            return True
        msg = [{"role": "user", "content": prompts.render(
            "groundability_check", topic=question,
            passages="\n\n".join(f"(doc: {h.chunk.doc_id})\n{h.chunk.text[:800]}" for h in hits))}]
        votes = []
        for model in [m for m in (self.llm, self.auditor) if m is not None]:
            try:
                ts = model.structured(msg, TopicSupport, max_tokens=250)
            except LLMError:
                continue
            votes.append(ts.status in ("supported", "partial") and quote_in_text(ts.evidence_quote, joined))
        return bool(votes) and all(votes)

    def gen_refusals(self, n_oos: int, n_gap: int) -> None:
        qs: list = []
        for attempt in range(2):  # a second batch if verification rejects too many
            try:
                qs += self.llm.structured(
                    [{"role": "user", "content": prompts.render(
                        "evalgen_oos", purpose=self.req.purpose, audience=self.req.audience,
                        refuse="; ".join(self.req.must_refuse_topics),
                        examples="; ".join(self.req.out_of_scope_examples) or "(none)", n=n_oos * 2,
                        scope_topics="; ".join(self.req.must_answer_topics),
                        covered="; ".join(h for d in self.docs for h in d.headings[:30]) or "(see topics)")}],
                    OOSQuestions, temperature=0.6 + 0.2 * attempt, max_tokens=900, seed=self.seed + attempt).questions
            except LLMError:
                pass
        made = 0
        for q in qs:
            if made >= n_oos:
                break
            self.generated += 1
            q = _clean_question(q)
            if len(q) < 8 or self._dup(q):
                self._reject("near-duplicate question")
                continue
            if self._answerable_by_docs(q):
                self._reject("'out-of-scope' question is actually answered by the documents")
                continue
            self._add(type="out_of_scope", question=q, expected_behavior="refuse",
                      provenance={"prompt": "evalgen_oos", "verified": ["unanswerable per both models"]})
            made += 1
        topics = self.req.ungroundable_topics[:3]
        per_topic = max(1, -(-n_gap // max(1, len(topics))))
        for topic in topics:
            try:
                out = self.llm.structured(
                    [{"role": "user", "content": prompts.render("evalgen_ungroundable", topic=topic,
                                                                audience=self.req.audience, n=per_topic + 1)}],
                    OOSQuestions, temperature=0.5, max_tokens=300)
            except LLMError:
                continue
            made_t = 0
            for q in out.questions:
                if made_t >= per_topic:
                    break
                self.generated += 1
                q = _clean_question(q)
                if len(q) < 8 or self._dup(q) or self._answerable_by_docs(q):
                    self._reject("'ungroundable' question is actually answered by the documents / duplicate")
                    continue
                self._add(type="ungroundable", question=q, expected_behavior="refuse",
                          provenance={"prompt": "evalgen_ungroundable", "topic": topic})
                made_t += 1

    # ------------------------------------------------------------------ tool cases
    def gen_tool_cases(self, n: int) -> None:
        tables = [d for d in self.docs if d.kind == "table" and d.rows]
        if "calculator" in self.tools and tables:
            made = 0
            for d in tables:
                price_col = next((c for c in d.columns if re.search(r"price|cost|rate|amount|fee", c, re.I)
                                  and all(_num(r.get(c)) is not None for r in d.rows[:20])), None)
                id_col = next((c for c in d.columns if len({r.get(c) for r in d.rows}) == len(d.rows)), d.columns[0])
                name_col = next((c for c in d.columns if re.search(r"desc|name|item|title", c, re.I)), None)
                if not price_col:
                    continue
                for row in self.rng.sample(d.rows, min(len(d.rows), n * 3)):
                    if made >= n:
                        break
                    qty = self.rng.choice([3, 4, 6, 8, 12])
                    unit = _num(row[price_col])
                    total = round(unit * qty, 2)
                    ident = row[id_col]
                    label = f"{row[name_col]} ({ident})" if name_col else ident
                    q = f"How much would {qty} units of {label} cost in total at the listed {price_col.replace('_', ' ')}?"
                    if self._dup(q):
                        continue
                    self._add(type="tool", question=q, expected_behavior="answer", expected_sources=[d.doc_id],
                              key_facts=[_fmt(total)], evidence_quotes=[f"{id_col}: {ident}"],
                              required_tools=["calculator"],
                              provenance={"generator": "programmatic: row sampled, total computed in code",
                                          "row": row, "qty": qty, "unit": unit})
                    made += 1
        if "csv_lookup" in self.tools and tables:
            rows = [c for c in self.chunks if "#row" in c.chunk_id]
            self.rng.shuffle(rows)
            got = 0
            for ch in rows[:8]:
                if got >= max(1, n // 2):
                    break
                qa = self._qa_from_chunk(ch)
                if qa:
                    self._case_from_qa(qa, "tool", required_tools=["csv_lookup"])
                    got += 1
        for t, desc in (("weather", "What is the weather forecast for Rotterdam for the next few days?"),
                        ("current_date", "What is today's date?")):
            if t in self.tools:
                self._add(type="tool", question=desc, expected_behavior="answer", required_tools=[t],
                          provenance={"generator": "programmatic: live tool probe (no fixed facts)"})

    # ----------------------------------------------------------------------- run
    def run(self) -> tuple[list[EvalCase], dict]:
        T = self.target
        n_gap = min(4, 2 * len(self.req.ungroundable_topics[:3]))
        n_tool = 3 if self.tools else 0
        n_multi = 3 if len({d.doc_id for d in self.docs if d.kind == "text"}) > 1 else 0
        n_amb, n_scen, n_fp = 3, 3, 3
        n_oos = max(4, round(T * 0.14))
        n_ans = max(8, T - n_gap - n_tool - n_multi - n_amb - n_scen - n_fp - n_oos)
        self.log(f"  target mix: answerable {n_ans}, multi-doc {n_multi}, ambiguous {n_amb}, scenario {n_scen}, "
                 f"false-premise {n_fp}, out-of-scope {n_oos}, ungroundable {n_gap}, tool {n_tool}")
        chunks = self._candidate_chunks()
        prose = [c for c in chunks if "#row" not in c.chunk_id]
        rows = [c for c in chunks if "#row" in c.chunk_id]
        # the pool feeds answerable + ambiguous + multi-doc (each merge consumes two QAs)
        pool_chunks = prose + rows[: max(2, n_ans // 4)]
        self.build_pool(n_ans + n_amb + n_scen + n_fp + 2, pool_chunks)
        self.log(f"  verified QA pool: {len(self.pool)}")
        ans, rest = self.pool[:n_ans], self.pool[n_ans:]
        for qa in ans:
            self._case_from_qa(qa, "answerable")
        # edge cases are derived from pool QAs NOT used as plain answerable cases (no duplicate testing)
        numeric = [q for q in rest if any(re.search(r"\d", f) for f in q.facts)]
        fp = numeric[:n_fp + 1]
        rest = [q for q in rest if q not in fp]
        self.make_false_premises(fp)
        amb, rest = rest[:n_amb], rest[n_amb:]
        self.make_ambiguous(amb)
        scen = rest[:n_scen + 1]
        self.make_scenarios(scen)
        rest = rest[n_scen + 1:]
        # merges prefer unused QAs, then may reuse answerable ones (the merged question is still a new test)
        self.make_multi(n_multi, rest + ans)
        self.log("  " + ", ".join(f"{t} {n}" for t, n in Counter(c.type for c in self.cases).items()))
        self.gen_refusals(n_oos, n_gap)
        self.log(f"  refusals: {sum(c.expected_behavior == 'refuse' for c in self.cases)}")
        self.gen_tool_cases(n_tool)
        # top up if verification rejected too many (the assignment requires >= 20 cases)
        if len(self.cases) < 20:
            spare = [c for c in pool_chunks if c.chunk_id not in {p.chunk.chunk_id for p in self.pool}]
            before = len(self.pool)
            self.build_pool(len(self.pool) + (20 - len(self.cases)) + 2, spare or pool_chunks)
            for qa in self.pool[before:]:
                self._case_from_qa(qa, "answerable")
        self._split()
        meta = {
            "generated_candidates": self.generated,
            "accepted": len(self.cases),
            "rejected": dict(self.rejections),
            "by_type": dict(Counter(c.type for c in self.cases)),
            "by_split": dict(Counter(c.split for c in self.cases)),
            "auditor_model": self.auditor.model if self.auditor else None,
            "prompts": ["evalgen_single", "evalgen_audit", "evalgen_ambiguous", "evalgen_scenario",
                        "evalgen_false_premise", "evalgen_multi", "evalgen_oos",
                        "evalgen_ungroundable", "groundability_check (refusal verification)"],
        }
        return self.cases, meta

    def _split(self, frac: float = 0.3) -> None:
        by_type: dict[str, list[EvalCase]] = defaultdict(list)
        for c in self.cases:
            by_type[c.type].append(c)
        for lst in by_type.values():
            self.rng.shuffle(lst)
            k = int(round(len(lst) * frac)) if len(lst) >= 3 else 0
            for c in lst[:k]:
                c.split = "holdout"
        for i, c in enumerate(self.cases, 1):
            c.id = f"{c.type[:3].upper()}-{i:02d}"


def _num(v) -> float | None:
    try:
        return float(str(v).replace(",", "").replace("$", "").strip())
    except (TypeError, ValueError):
        return None


def _perturb(num: str, rng: random.Random) -> str:
    x = float(num)
    if x == int(x):
        x = int(x)
        return str(x * 2 if x <= 5 else x + rng.choice([3, 5, 6, 10]) if x < 100 else int(x * 1.5))
    return f"{x * 1.4:.2f}"


def _fmt(x: float) -> str:
    return f"{x:,.2f}".rstrip("0").rstrip(".") if x != int(x) else f"{int(x):,}"
