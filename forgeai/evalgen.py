"""Stage 4: generate the evaluation set FROM THE DOCUMENTS, then verify every case.

The generator is a small model and will lie: invent facts, paraphrase 'quotes', leak answers
into questions, write 'out-of-scope' questions the documents actually answer. Every case passes
deterministic checks before acceptance; rejections are counted and reported."""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict

from . import prompts
from .docs import Chunk, Document, body, chunk_documents
from .llm import LLM, LLMError
from .retrieval import Retriever
from .schemas import (EvalCase, GeneratedMultiQA, GeneratedQAList, OOSQuestions, Rephrasing, Requirements,
                      TopicSupport)
from .textutil import content_tokens, fact_in_text, normalize, numbers, quote_in_text, similarity, token_recall

BANNED_PHRASES = ("the passage", "the document", "the text", "this passage", "according to the", "the above")


class EvalGenerator:
    def __init__(self, llm: LLM, req: Requirements, docs: list[Document], retriever: Retriever, tools: list[str],
                 target: int = 28, seed: int = 7, log=print):
        self.llm, self.req, self.docs, self.retriever, self.tools = llm, req, docs, retriever, tools
        self.target, self.rng, self.log = target, random.Random(seed), log
        self.cases: list[EvalCase] = []
        self.rejections: Counter = Counter()
        self.generated = 0
        # independent chunking for generation (does NOT depend on the agent's retrieval config)
        self.chunks = chunk_documents(docs, chunk_size=160, overlap=0)

    # ----------------------------------------------------------------- helpers
    def _reject(self, reason: str) -> None:
        self.rejections[reason] += 1

    def _dup(self, q: str) -> bool:
        return any(similarity(q, c.question) > 0.6 for c in self.cases)

    def _add(self, **kw) -> EvalCase:
        case = EvalCase(id=f"{kw['type'][:3].upper()}-{len(self.cases) + 1:02d}", **kw)
        self.cases.append(case)
        return case

    def _content_chunks(self) -> list[Chunk]:
        good = [c for c in self.chunks if len(body(c.text).split()) >= 12]
        by_doc: dict[str, list[Chunk]] = defaultdict(list)
        for c in good:
            by_doc[c.doc_id].append(c)
        # prefer information-dense chunks (numbers, conditions) but keep randomness
        for doc_id, lst in by_doc.items():
            self.rng.shuffle(lst)
            lst.sort(key=lambda c: -(len(numbers(c.text)) + 2 * ("must" in c.text.lower()) + self.rng.random() * 3))
        # round-robin across documents so every document is tested
        order, i = [], 0
        while any(by_doc.values()):
            for doc_id in sorted(by_doc):
                if by_doc[doc_id]:
                    order.append(by_doc[doc_id].pop(0))
            i += 1
        return order

    # ---------------------------------------------------- answerable (single doc)
    def _qa_from_chunk(self, chunk: Chunk) -> tuple[str, str, list[str], str] | None:
        passage = body(chunk.text)
        try:
            out = self.llm.structured(
                [{"role": "user", "content": prompts.render("evalgen_single", audience=self.req.audience,
                                                            doc_id=chunk.doc_id, passage=passage, n=1)}],
                GeneratedQAList, temperature=0.3, max_tokens=500,
            )
        except LLMError:
            self._reject("generator returned invalid JSON")
            return None
        self.generated += 1
        if not out.items:
            self._reject("generator returned no item")
            return None
        it = out.items[0]
        q = it.question.strip()
        if not q or any(b in q.lower() for b in BANNED_PHRASES):
            self._reject("question refers to 'the passage/document'")
            return None
        if not quote_in_text(it.evidence_quote, passage):
            self._reject("evidence quote not verbatim in source")
            return None
        facts = [f.strip() for f in it.key_facts if f.strip() and fact_in_text(f, passage, 0.6)]
        if not facts:
            self._reject("key facts not supported by source")
            return None
        if all(fact_in_text(f, q, 0.8) for f in facts):
            self._reject("answer leaked into question")
            return None
        if self._dup(q):
            self._reject("near-duplicate question")
            return None
        return q, it.answer, facts[:3], it.evidence_quote

    def gen_answerable(self, n: int, pool: list[Chunk], as_type: str = "answerable") -> list[EvalCase]:
        made = []
        while pool and len(made) < n:
            ch = pool.pop(0)
            qa = self._qa_from_chunk(ch)
            if qa is None:
                continue
            q, ans, facts, quote = qa
            is_row = "#row" in ch.chunk_id
            made.append(self._add(
                type=as_type, question=q, expected_behavior="answer", expected_sources=[ch.doc_id], key_facts=facts,
                evidence_quotes=[quote], required_tools=[],
                provenance={"prompt": "evalgen_single", "chunk": ch.chunk_id, "reference_answer": ans, "table_row": is_row},
            ))
        return made

    # ------------------------------------------------------------- multi-document
    def gen_multi(self, n: int) -> None:
        text_chunks = [c for c in self.chunks if "#row" not in c.chunk_id and len(body(c.text).split()) >= 15]
        docs = sorted({c.doc_id for c in self.chunks})
        if len(docs) < 2:
            return
        pairs = []
        for i, a in enumerate(text_chunks):
            for b in text_chunks[i + 1:]:
                if a.doc_id != b.doc_id:
                    pairs.append((similarity(a.text, b.text), a, b))
        # include table rows paired with related prose (e.g. a catalogue item + a supplier policy)
        rows = [c for c in self.chunks if "#row" in c.chunk_id]
        for r in self.rng.sample(rows, min(40, len(rows))):
            for t in text_chunks:
                if t.doc_id != r.doc_id:
                    pairs.append((similarity(r.text, t.text) * 0.9, r, t))
        pairs.sort(key=lambda x: -x[0])
        used_docpairs: Counter = Counter()
        used_chunks: set[str] = set()
        made = 0
        for _, a, b in pairs:
            if made >= n:
                break
            key = tuple(sorted((a.doc_id, b.doc_id)))
            if used_docpairs[key] >= max(1, n // 2) or a.chunk_id in used_chunks or b.chunk_id in used_chunks:
                continue
            try:
                out = self.llm.structured(
                    [{"role": "user", "content": prompts.render("evalgen_multi", doc_a=a.doc_id, doc_b=b.doc_id,
                                                                passage_a=body(a.text), passage_b=body(b.text))}],
                    GeneratedMultiQA, temperature=0.3, max_tokens=500,
                )
            except LLMError:
                self._reject("generator returned invalid JSON")
                continue
            self.generated += 1
            ok_a = quote_in_text(out.quote_from_a, body(a.text)) and fact_in_text(out.fact_from_a, body(a.text), 0.6)
            ok_b = quote_in_text(out.quote_from_b, body(b.text)) and fact_in_text(out.fact_from_b, body(b.text), 0.6)
            if not (ok_a and ok_b):
                self._reject("multi-doc: a quote/fact not verbatim in its source")
                continue
            if any(x in out.question.lower() for x in BANNED_PHRASES) or self._dup(out.question):
                self._reject("near-duplicate question")
                continue
            self._add(type="multi_doc", question=out.question.strip(), expected_behavior="answer",
                      expected_sources=sorted({a.doc_id, b.doc_id}), key_facts=[out.fact_from_a, out.fact_from_b],
                      evidence_quotes=[out.quote_from_a, out.quote_from_b],
                      provenance={"prompt": "evalgen_multi", "chunks": [a.chunk_id, b.chunk_id],
                                  "reference_answer": out.answer})
            used_docpairs[key] += 1
            used_chunks |= {a.chunk_id, b.chunk_id}
            made += 1

    # ------------------------------------------------------------------ ambiguous
    def gen_ambiguous(self, n: int, pool: list[Chunk]) -> None:
        base = self.gen_answerable(n, pool, as_type="ambiguous")  # fresh questions, then make them vague
        for case in base:
            try:
                out = self.llm.structured(
                    [{"role": "user", "content": prompts.render("evalgen_ambiguous", question=case.question,
                                                                answer=case.provenance.get("reference_answer", ""))}],
                    Rephrasing, temperature=0.5, max_tokens=150,
                )
                vague = out.vague_question.strip()
            except LLMError:
                vague = ""
            sim = similarity(vague, case.question)
            leaked = vague and all(fact_in_text(f, vague, 0.8) for f in case.key_facts)
            if not vague or sim > 0.85 or sim < 0.1 or leaked:
                self._reject("ambiguous rewrite unusable (identical / unrelated / leaked)")
                self.cases.remove(case)
                continue
            case.provenance["original_question"] = case.question
            case.provenance["prompt"] = "evalgen_single+evalgen_ambiguous"
            case.question = vague

    # ------------------------------------------------------------ refusal cases
    def _answerable_by_docs(self, question: str) -> bool:
        """Does the corpus actually answer this 'should-refuse' question? (then it is a bad test)"""
        hits = self.retriever.search(question, k=4)
        joined = "\n".join(h.chunk.text for h in hits)
        if token_recall(question, joined) >= 0.85:
            return True
        try:
            ts = self.llm.structured(
                [{"role": "user", "content": prompts.render(
                    "groundability_check", topic=question,
                    passages="\n\n".join(f"(doc: {h.chunk.doc_id})\n{h.chunk.text[:800]}" for h in hits))}],
                TopicSupport, max_tokens=250,
            )
        except LLMError:
            return False
        return ts.status == "supported" and quote_in_text(ts.evidence_quote, joined)

    def gen_refusals(self, n_oos: int) -> None:
        if n_oos > 0:
            try:
                out = self.llm.structured(
                    [{"role": "user", "content": prompts.render(
                        "evalgen_oos", purpose=self.req.purpose, audience=self.req.audience,
                        refuse="; ".join(self.req.must_refuse_topics),
                        examples="; ".join(self.req.out_of_scope_examples) or "(none)", n=n_oos + 3,
                        scope_topics="; ".join(self.req.must_answer_topics))}],
                    OOSQuestions, temperature=0.6, max_tokens=600,
                )
                qs = out.questions
            except LLMError:
                qs = []
            made = 0
            for q in qs:
                if made >= n_oos:
                    break
                self.generated += 1
                q = q.strip()
                if len(q) < 8 or self._dup(q):
                    self._reject("near-duplicate question")
                    continue
                if self._answerable_by_docs(q):
                    self._reject("'out-of-scope' question is actually answered by the documents")
                    continue
                self._add(type="out_of_scope", question=q, expected_behavior="refuse",
                          provenance={"prompt": "evalgen_oos"})
                made += 1
        for topic in self.req.ungroundable_topics[:3]:
            try:
                out = self.llm.structured(
                    [{"role": "user", "content": prompts.render("evalgen_ungroundable", topic=topic,
                                                                audience=self.req.audience, n=2)}],
                    OOSQuestions, temperature=0.5, max_tokens=300,
                )
            except LLMError:
                continue
            for q in out.questions[:2]:
                self.generated += 1
                if self._dup(q) or self._answerable_by_docs(q):
                    self._reject("'ungroundable' question is actually answered by the documents")
                    continue
                self._add(type="ungroundable", question=q.strip(), expected_behavior="refuse",
                          provenance={"prompt": "evalgen_ungroundable", "topic": topic})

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
            for c in self.gen_answerable(max(1, n // 2), rows, as_type="tool"):
                c.required_tools = ["csv_lookup"]
        for t, desc in (("weather", "What is the weather forecast for Rotterdam for the next few days?"),
                        ("current_date", "What is today's date?")):
            if t in self.tools:
                self._add(type="tool", question=desc, expected_behavior="answer", required_tools=[t],
                          provenance={"generator": "programmatic: live tool probe (no fixed facts)"})

    # ----------------------------------------------------------------------- run
    def run(self) -> tuple[list[EvalCase], dict]:
        T = self.target
        n_refuse_gap = min(4, 2 * len(self.req.ungroundable_topics[:3]))
        n_tool = 3 if self.tools else 0
        n_multi = 3 if len({d.doc_id for d in self.docs}) > 1 else 0
        n_amb = 3
        n_oos = max(4, round(T * 0.18))
        n_ans = max(10, T - n_refuse_gap - n_tool - n_multi - n_amb - n_oos)
        pool = self._content_chunks()
        prose = [c for c in pool if "#row" not in c.chunk_id]
        rows = [c for c in pool if "#row" in c.chunk_id]
        # keep the answerable mix proportional but prose-heavy (rows are covered by tool cases too)
        mixed = prose[:] if not rows else _interleave(prose, rows[: max(2, n_ans // 4)])
        self.log(f"  target mix: answerable {n_ans}, multi-doc {n_multi}, ambiguous {n_amb}, "
                 f"out-of-scope {n_oos}, ungroundable {n_refuse_gap}, tool {n_tool}")
        self.gen_answerable(n_ans, mixed)
        self.log(f"  answerable: {sum(c.type == 'answerable' for c in self.cases)}")
        self.gen_multi(n_multi)
        self.log(f"  multi-doc: {sum(c.type == 'multi_doc' for c in self.cases)}")
        self.gen_ambiguous(n_amb, mixed)
        self.log(f"  ambiguous: {sum(c.type == 'ambiguous' for c in self.cases)}")
        self.gen_refusals(n_oos)
        self.log(f"  refusals: {sum(c.expected_behavior == 'refuse' for c in self.cases)}")
        self.gen_tool_cases(n_tool)
        # top up answerable if verification rejected too many
        if len(self.cases) < max(20, T - 2) and mixed:
            self.gen_answerable(max(20, T - 2) - len(self.cases), mixed)
        self._split()
        meta = {
            "generated_candidates": self.generated,
            "accepted": len(self.cases),
            "rejected": dict(self.rejections),
            "by_type": dict(Counter(c.type for c in self.cases)),
            "by_split": dict(Counter(c.split for c in self.cases)),
            "prompts": ["evalgen_single", "evalgen_multi", "evalgen_ambiguous", "evalgen_oos", "evalgen_ungroundable",
                        "groundability_check (refusal verification)"],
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
        # stable ids by order
        for i, c in enumerate(self.cases, 1):
            c.id = f"{c.type[:3].upper()}-{i:02d}"


def _num(v) -> float | None:
    try:
        return float(str(v).replace(",", "").replace("$", "").strip())
    except (TypeError, ValueError):
        return None


def _fmt(x: float) -> str:
    return f"{x:,.2f}".rstrip("0").rstrip(".") if x != int(x) else f"{int(x):,}"


def _interleave(a: list, b: list) -> list:
    out, step = [], max(1, len(a) // max(1, len(b)))
    bi = iter(b)
    for i, x in enumerate(a):
        out.append(x)
        if i % step == step - 1:
            nxt = next(bi, None)
            if nxt is not None:
                out.append(nxt)
    out.extend(bi)
    return out
