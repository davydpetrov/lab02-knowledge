"""Автоматичний прогін експерименту з автозбереженням після кожного запиту."""
import json
import time
from pathlib import Path
from agent.loop import run_agent
from baseline import RAG_TEMPLATE, _generate_with_retry, one_shot_answer
from eval.citations import check_citations
from kb.tools import build_tools

OUT_PATH = Path("eval/experiment_results.json")

CASES = [
    ("A", "Скільки токенів має словник GPT-4o (o200k_base) і яка бібліотека рахує їх локально?"),
    ("B", "Як пов'язані локальний DLP-сканер, ентропія Шеннона та маскування секретів?"),
    ("C", "Опиши всі чотири компоненти архітектури нашого розширення Manifest V3 та її обмеження безпеки"),
    ("D", "Як працює токенізатор SentencePiece у моделі LLaMA 3?"),
    ("E", "Який поріг ентропії Шеннона та мінімальну довжину рядка встановлено в нашому DLP-сканері, і скільки балів знімає один логічний конфлікт у нашій формулі PQI?"),
]


def main() -> None:
    results = json.loads(OUT_PATH.read_text(encoding="utf-8")) if OUT_PATH.exists() else []
    done = {r["type"] for r in results}

    for code, query in CASES:
        if code in done:
            print(f"[SKIP] {code} вже є в {OUT_PATH}")
            continue

        print(f"\n================ [{code}] {query} ================")
        row = {"type": code, "query": query, "modes": {}}

        # 1. One-shot
        t0 = time.perf_counter()
        ans = one_shot_answer(query)
        dt = round(time.perf_counter() - t0, 2)
        row["modes"]["oneshot"] = {"answer": ans, "llm_calls": 1, "embed_calls": 0, "time_s": dt, "citations": None}
        print(f"[oneshot] {dt}s | {ans[:100].replace(chr(10), ' ')}...")
        time.sleep(3)

        # 2. Naive RAG
        tools = build_tools()
        t0 = time.perf_counter()
        frags = tools.search_knowledge(query)
        ans = _generate_with_retry(RAG_TEMPLATE.format(fragments=frags, question=query))
        dt = round(time.perf_counter() - t0, 2)
        cit = check_citations(ans, [frags])
        row["modes"]["rag"] = {
            "answer": ans,
            "llm_calls": 1,
            "embed_calls": tools.store.embedder.calls,
            "time_s": dt,
            "citations": cit,
        }
        print(f"[rag]     {dt}s | grounded={cit['grounded']} ({cit['valid']}/{cit['cited']})")
        time.sleep(3)

        # 3. Agent
        tools = build_tools()
        t0 = time.perf_counter()
        state = run_agent(query, tools)
        dt = round(time.perf_counter() - t0, 2)
        obs = [r["observation"] for r in state.trace if r["observation"]]
        cit = check_citations(state.final_answer or "", obs)
        row["modes"]["agent"] = {
            "answer": state.final_answer,
            "steps": state.step,
            "llm_calls": state.llm_calls,
            "embed_calls": tools.store.embedder.calls,
            "stop_reason": state.stop_reason,
            "time_s": dt,
            "citations": cit,
        }
        print(f"[agent]   {dt}s | steps={state.step} llm={state.llm_calls} emb={tools.store.embedder.calls} | grounded={cit['grounded']} ({cit['valid']}/{cit['cited']})")

        results.append(row)
        OUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[SAVED] {code} -> {OUT_PATH}")
        time.sleep(4)

    print(f"\nALL DONE! Results saved in {OUT_PATH}")


if __name__ == "__main__":
    main()
