"""Does linguonnx translate(tgt="pt-BR"/"pt-PT") give the right Portuguese variant?

Usage: python benchmarks/pt_variant.py benchmarks/pt_variant [--model ID] [--tgts pt-BR,pt-PT]   (from the repo root)
Each English sentence carries one marker whose pt-PT and pt-BR forms differ.
"""
import argparse, json, re, time
from importlib.metadata import version
from pathlib import Path

NONE = r"(?!)"  # a form shared by both varieties marks neither
# (english, marker, PT regex, BR regex); matched on the lowercased output.
CASES = [
    ("We missed the bus this morning.", "bus", r"autocarro", r"ônibus"),
    ("The train leaves at noon.", "train", r"comboio", r"\btrem\b|\btrens\b"),
    ("My cell phone is out of battery.", "cell phone", r"telemóve", r"celular"),
    ("I had breakfast at seven.", "breakfast", r"pequeno[- ]almoço", r"café da manhã"),
    ("The user must enter a password.", "user", r"utilizador", r"usuário"),
    ("The screen is too bright.", "screen", r"ecrã", r"\btela"),
    ("I am eating an apple.", "progressive eat", r"\ba comer", r"comendo"),
    ("The fridge is empty.", "fridge", r"frigorífico", r"geladeira|refrigerador"),
    ("She bought an ice cream.", "ice cream", r"\bgelado", r"sorvete"),
    ("Please save the file.", "file", r"ficheiro", r"arquivo"),
    ("Our team won the game.", "team", r"equipa", r"equipe"),
    ("Where is the toilet?", "toilet", r"casa de banho", r"banheiro|toalete|sanitário"),
    ("I drink orange juice every day.", "juice", r"\bsumo", r"\bsuco"),
    ("You must register before Friday.", "register", r"registar", r"registrar|cadastrar"),
    ("I will contact the manager tomorrow.", "contact", r"contact", r"contat"),
    ("I am drinking coffee.", "progressive drink", r"\ba beber", r"bebendo"),
    ("He is reading a book.", "progressive read", r"\ba ler", r"lendo"),
    ("The sandwich is delicious.", "sandwich", r"\bsandes", NONE),
    ("We walked along the sidewalk.", "sidewalk", NONE, NONE),
    ("The truck is blocking the road.", "truck", r"camião|camiões", r"caminhão|caminhões"),
    ("Click the mouse button.", "mouse", r"\brato", r"\bmouse"),
    ("The goalkeeper saved the penalty.", "goalkeeper", r"guarda-redes", r"goleiro"),
    ("The shower is broken.", "shower", NONE, NONE),
    ("The ticket office is closed.", "ticket office", r"bilheteira", r"bilheteria"),
    ("The trash can is full.", "trash can", r"caixote", r"lixeira"),
    ("I broke the cup.", "cup", r"chávena", r"xícara"),
    ("He wears sneakers.", "sneakers", r"sapatilhas|\bténis", r"\btênis"),
    ("The pedestrian crossing is new.", "pedestrian crossing", r"passadeira", r"faixa de pedestre"),
    ("I am working today.", "progressive work", r"\ba trabalhar", r"trabalhando"),
    ("He is waiting for me.", "progressive wait", r"à (minha |sua )?espera|\ba esperar", r"esperando"),
]


def classify(out, pt, br):
    o = out.lower()
    p, b = bool(re.search(pt, o)), bool(re.search(br, o))
    return "both" if p and b else "PT" if p else "BR" if b else "neither"


def main(out_dir, model, tgts):
    from linguonnx import load_translator
    out_dir = Path(out_dir)
    t0 = time.time()
    tr = load_translator(models=[model])
    tokens = {tgt: tr.target_token(model, tgt) for tgt in tgts}
    rows, counts = [], {tgt: {} for tgt in tgts}
    for i, (en, marker, pt, br) in enumerate(CASES, 1):
        for tgt in tgts:
            out = tr.translate(en, src="en", tgt=tgt, model=model)
            cls = classify(out, pt, br)
            counts[tgt][cls] = counts[tgt].get(cls, 0) + 1
            rows.append((i, en, marker, tgt, out, cls))
    with open(out_dir / "results.tsv", "w", encoding="utf-8") as f:
        f.write("id\tenglish\tmarker\ttgt\toutput\tclass\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")
    summary = {
        "model": model,
        "model_revision": tr._entries[model].get("revision"),
        "linguonnx_version": version("linguonnx"),
        "onnxruntime": version("onnxruntime"),
        "target_tokens": tokens,
        "sentences": len(CASES),
        "counts": counts,
        "seconds": round(time.time() - t0, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--model", default="opus-mt-en-pt-int8")
    ap.add_argument("--tgts", default="pt-BR,pt-PT")
    a = ap.parse_args()
    main(a.out_dir, a.model, a.tgts.split(","))
