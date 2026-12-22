import sys, torch, json, dataclasses
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from transformers import AutoTokenizer
from er.data.mixture import load_jsonl
from er.train.run import build_model, model_kw_from_ckpt
from er.train.loop import micro_batches, load_checkpoint
from er.device import pick_device
R = f"{ROOT}/"
dev = pick_device(None); tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
def run(m, ex, mode):
    preds, golds = [], []
    with torch.no_grad():
        for i in range(0, len(ex), 8):
            for b, _ in micro_batches(ex[i:i + 8], tok, 2048, 8192):
                b = b.to(dev); H = m.backbone(b.input_ids, b.attention_mask)
                O, masks = m.race_inputs(b, H); H, O = H.float(), O.float()
                if mode == "full": masks = None
                om = b.option_qidx >= 0; s = m.cell.init_state(O, b.option_qidx); A = 0
                for t in range(8):
                    s, e = m.cell.step(s, H, m.step_mask(b, masks, t), om); A = A + e.float()
                A = A.cpu(); tg = b.targets.cpu(); oq = b.option_qidx.cpu()
                for r in range(A.shape[0]):
                    for q in oq[r][oq[r] >= 0].unique().tolist():
                        mk = oq[r] == q
                        if mk.sum() < 2: continue
                        preds.append(int(A[r][mk].argmax())); golds.append(int(tg[r][mk].argmax()))
    return preds, golds
out = {}
for ck in sys.argv[1:]:
    m = build_model("race", beta=0.5, n_mem=8, **model_kw_from_ckpt(R + ck)); load_checkpoint(m, R + ck); m.to(dev).eval()
    for name in ["td_test", "td_defswap_test"]:
        ex = load_jsonl(R + f"data/processed_v1/{name}.jsonl"); ex = ex[:: max(1, len(ex) // 160)][:160]
        shuf = [dataclasses.replace(e, state=ex[(i + 1) % len(ex)].state) for i, e in enumerate(ex)]
        p0, g = run(m, ex, "chunk"); pf, _ = run(m, ex, "full"); ps, _ = run(m, shuf, "chunk")
        acc = lambda p: round(sum(a == b for a, b in zip(p, g)) / len(g), 3)
        agree = lambda p: round(sum(a == b for a, b in zip(p, p0)) / len(g), 3)
        print(json.dumps({"ckpt": ck, "set": name, "n": len(g), "acc_chunk": acc(p0), "acc_full_state_every_step": acc(pf),
              "acc_state_shuffled": acc(ps), "agree_shuffled_vs_real": agree(ps), "agree_full_vs_chunk": agree(pf),
              "distinct_pred_patterns": len(set(p0))}), flush=True)
