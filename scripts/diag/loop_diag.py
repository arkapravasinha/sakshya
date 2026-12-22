import sys, torch, json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from transformers import AutoTokenizer
from er.data.mixture import load_jsonl
from er.train.run import build_model, model_kw_from_ckpt
from er.train.loop import micro_batches, _autocast, load_checkpoint
from er.device import pick_device
R = f"{ROOT}/"
dev = pick_device(None)
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")
ckpt = sys.argv[1] if len(sys.argv) > 1 else R + "checkpoints/race_v2"
m = build_model("race", beta=0.5, n_mem=8, **model_kw_from_ckpt(ckpt)); load_checkpoint(m, ckpt); m.to(dev).eval()
T = 8
for name in ["test", "td_test"]:
    ex = load_jsonl(R + f"data/processed/{name}.jsonl")
    ex = ex[:: max(1, len(ex) // 160)][:160]
    acc = torch.zeros(T); n = 0; flips = 0; flip_good = 0; flip_bad = 0
    cos_sum = torch.zeros(T); rank_change = torch.zeros(T)
    dstate = torch.zeros(T); enorm = torch.zeros(T)
    with torch.no_grad():
        for i in range(0, len(ex), 8):
            for b, _ in micro_batches(ex[i:i + 8], tok, 2048, 8192):
                b = b.to(dev)
                # manual forward to capture state per step
                H = m.backbone(b.input_ids, b.attention_mask)
                O, masks = m.race_inputs(b, H); H, O = H.float(), O.float()
                om = b.option_qidx >= 0
                s = m.cell.init_state(O, b.option_qidx); es = []; prev = s
                for t in range(T):
                    s, e = m.cell.step(s, H, m.step_mask(b, masks, t), om); es.append(e.float())
                    dstate[t] += ((s - prev).norm(dim=-1).mean() / prev.norm(dim=-1).mean()).item(); prev = s
                E = torch.stack(es).cpu(); A = E.cumsum(0); tg = b.targets.cpu(); oq = b.option_qidx.cpu()
                for r in range(E.shape[1]):
                    for q in oq[r][oq[r] >= 0].unique().tolist():
                        mk = oq[r] == q
                        if mk.sum() < 2: continue
                        gold = int(tg[r][mk].argmax())
                        a = A[:, r][:, mk]; e = E[:, r][:, mk]
                        ec = e - e.mean(-1, keepdim=True)
                        preds = a.argmax(-1)
                        acc += (preds == gold).float()
                        cos_sum += torch.nn.functional.cosine_similarity(ec, ec[0:1].expand_as(ec), dim=-1).nan_to_num(1.0).cpu()
                        enorm += ec.norm(dim=-1).cpu()
                        rank_change += (e.argmax(-1) != e[0].argmax()).float().cpu()
                        if preds[-1] != preds[0]:
                            flips += 1
                            flip_good += int(preds[-1] == gold); flip_bad += int(preds[0] == gold)
                        n += 1
    nb = (len(ex) + 7) // 8
    print(json.dumps({"set": name, "n_q": n,
        "acc_by_step": [round(x, 3) for x in (acc / n).tolist()],
        "flip_rate_A1_vs_A8": round(flips / n, 4), "flips_fixed": flip_good, "flips_broke": flip_bad,
        "cos(e_t, e_1)": [round(x, 3) for x in (cos_sum / n).tolist()],
        "frac_e_t_top_differs_from_e_1": [round(x, 3) for x in (rank_change / n).tolist()],
        "|e_t| centered": [round(x, 3) for x in (enorm / n).tolist()],
        "rel_state_change": [round(x, 3) for x in (dstate / nb).tolist()]}))
