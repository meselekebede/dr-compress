"""GPU-hour budget of the final design from MEASURED times (Kaggle T4, batch 32, 50,000 steps) and stated assumptions.
Measured: C0 BERT 6.00 h train / 3.81 h eval; C1 DistilBERT 3.05 / 2.05; C1 MiniLM 1.33 / 0.93; C2 BERT->DistilBERT 2.90 train;
teacher margins (BERT) 1.66 h once per teacher. Assumptions (all unmeasured): RoBERTa-base = BERT-base times; C2 training time = C1 time of the
same student; a pruned model costs f x the full model per step and per passage (f = kept layers / 6; embeddings and fixed overheads make the
true f larger, so savings are overestimated); phase 1 of C3-C5 is NOT retrained: they start from the step-N/2 checkpoint of C1 (C3, C5) or C2 (C4), as pipeline.run_pruned does, so only the N/2 recovery steps are counted.
"""
T = dict(bert=(6.00, 3.81), roberta=(6.00, 3.81), distilbert=(3.05, 2.05), minilm=(1.33, 0.93))   # (train h, eval h)
MARGINS = dict(bert=1.66, roberta=1.70)
F = dict(L1=4 / 6, L2=2 / 6)
DONE = {"C0:bert", "C1:distilbert", "C1:minilm", "C2:bert:distilbert"}    # trained; C2 evaluation is running


def models():
    m = []
    for t in ("bert", "roberta"):
        m.append((f"C0:{t}", *T[t]))
    for s in ("distilbert", "minilm"):
        m.append((f"C1:{s}", *T[s]))
    for t in ("bert", "roberta"):
        for s in ("distilbert", "minilm"):
            m.append((f"C2:{t}:{s}", 2.90 if (t, s) == ("bert", "distilbert") else T[s][0], T[s][1]))
    for s in ("distilbert", "minilm"):
        for l, f in F.items():
            tr, ev = T[s]
            m.append((f"C3:{s}:{l}", 0.5 * tr * f, ev * f))
    for c in ("C4", "C5"):
        for t in ("bert", "roberta"):
            for s in ("distilbert", "minilm"):
                for l, f in F.items():
                    tr, ev = T[s]
                    m.append((f"{c}:{t}:{s}:{l}", 0.5 * tr * f, ev * f))
    return m


def main():
    rows = models()
    done_eval = {"C0:bert", "C1:distilbert", "C1:minilm"}
    rem_train = rem_eval = 0.0
    out = ["| Task | Train (h) | Eval (h) | Status |", "|---|---:|---:|---|"]
    for name, tr, ev in rows:
        st = "trained+evaluated" if name in done_eval else ("trained, eval running" if name in DONE else "to do")
        if name not in DONE:
            rem_train += tr
        if name not in done_eval:
            rem_eval += ev
        out.append(f"| {name} | {tr:.2f} | {ev:.2f} | {st} |")
    marg = MARGINS["roberta"]                                  # BERT margins already computed
    all_train = sum(r[1] for r in rows) + sum(MARGINS.values())
    all_eval = sum(r[2] for r in rows)
    # extra seeds for the primary pairing (BERT -> DistilBERT): C1, C2, and C3-C5 at both levels, two further seeds
    extra = 0.0
    for name, tr, ev in rows:
        if name in ("C1:distilbert", "C2:bert:distilbert") or (name[:2] in ("C3", "C4", "C5") and ":distilbert:" in name and (name[:2] == "C3" or ":bert:" in name)):
            extra += tr + ev
    print("\n".join(out))
    print(f"\nWhole 28-model design, one seed: training {all_train:.1f} h (incl. margins {sum(MARGINS.values()):.2f} h) + evaluation {all_eval:.1f} h = {all_train + all_eval:.1f} h")
    print(f"Remaining now: training {rem_train + marg:.1f} h (incl. RoBERTa margins {marg:.2f}) + evaluation {rem_eval:.1f} h = {rem_train + marg + rem_eval:.1f} h")
    print(f"Two further seeds of the primary pairing (C1, C2, C3-C5 both levels, no margin recomputation): {2 * extra:.1f} h")
    print(f"Remaining + two further seeds: {rem_train + marg + rem_eval + 2 * extra:.1f} h; by weekly quota")
    tot = rem_train + marg + rem_eval + 2 * extra
    for q in (13, 20, 30):
        print(f"  {q} h/week: {tot / q:.1f} weeks")


if __name__ == "__main__":
    main()
