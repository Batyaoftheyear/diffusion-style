"""Графики, сравнительные галереи и материалы для анализа."""
import base64
from collections import defaultdict
from html import escape
from io import BytesIO
from pathlib import Path
import json
import shutil
import numpy as np
from PIL import Image, ImageDraw
from ..config import fingerprint, safe_path, work_root
from ..io import file_sha, read_json, write_csv, write_json
from ..preprocessing import load_rgb
from .analysis import materials, mean_by_photo
from .generation import checked_record
from .plan import jobs


def label(case):
    if case["method"] == "controlnet":
        return "SD + ControlNet"
    if case["method"] == "lora":
        return f"LoRA r{case['rank']}, s={case['scale']}, {case['schedule']}"
    return f"IP s={case['scale']}, {case['schedule']}, {case['reference_id']}"


def common_stats(rows, case_ids, metric, seed=None):
    lookups = [{(r["photo_id"], r["seed"]): r for r in rows if r["case_id"] == case_id and
                (seed is None or r["seed"] == seed)} for case_id in case_ids]
    keys = set.intersection(*(set(lookup) for lookup in lookups)) if lookups else set()
    result = []
    for lookup in lookups:
        per_photo = list(mean_by_photo([lookup[key] for key in sorted(keys)], metric).values())
        result.append((float(np.mean(per_photo)) if per_photo else np.nan,
                       float(np.std(per_photo, ddof=1)) if len(per_photo) > 1 else 0))
    return result, len({photo for photo, _ in keys})


def charts(c, root, cohort, output, summary, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    cases = summary["cases"]
    def bars(name, chosen, labels=None, seed=None):
        if not chosen:
            return
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        ids = [row["case_id"] for row in chosen]
        for ax, metric in zip(axes, ("edge_f1", "dino_cosine")):
            stats, n = common_stats(rows, ids, metric, seed)
            if not n:
                ax.text(.5, .5, "Нет общих успешных пар", ha="center")
                continue
            ax.bar(np.arange(len(chosen)), [v[0] for v in stats], yerr=[v[1] for v in stats],
                   capsize=3, color=["#3572a6" if r["method"] == "lora" else "#ce8e34" if r["method"] == "ip" else "#7c8893" for r in chosen])
            ax.set_xticks(np.arange(len(chosen)), labels or [label(row) for row in chosen], rotation=30, ha="right")
            ax.set_ylabel(metric)
            ax.set_title(f"Общие пары; фото n={n}; среднее ± SD")
            ax.grid(axis="y", alpha=.25)
        fig.tight_layout()
        fig.savefig(output / f"{name}.png", dpi=150)
        plt.close(fig)
    bars("constant_methods", [r for r in cases if r["schedule"] == "constant" and
         (summary["phase"] == "test" or r["method"] == "controlnet" or r["method"] == "lora" and r["rank"] == 8 and r["scale"] == .8 or
          r["method"] == "ip" and r["scale"] == .6 and r["reference_id"] == cohort["main_reference_id"])])
    for method, scale in (("lora", .8), ("ip", .6)):
        chosen = [r for r in cases if r["method"] == method and
                  (summary["phase"] == "test" or r["scale"] == scale and
                  (method != "lora" or r["rank"] == 8) and
                  (method != "ip" or r["reference_id"] == cohort["main_reference_id"]))]
        bars(f"{method}_schedules", chosen, [r["schedule"] for r in chosen], c["generation_seeds"][0])
    if summary["phase"] == "validation":
        for rank in c["training"]["ranks"]:
            chosen = sorted([r for r in cases if r["method"] == "lora" and r["rank"] == rank and r["schedule"] == "constant"], key=lambda r:r["scale"])
            bars(f"lora_rank_{rank}_weights", chosen, [str(r["scale"]) for r in chosen])
        for scale in c["experiments"]["lora_scales"]:
            chosen = sorted([r for r in cases if r["method"] == "lora" and r["scale"] == scale and r["schedule"] == "constant"], key=lambda r:r["rank"])
            bars(f"lora_weight_{scale}_ranks", chosen, [str(r["rank"]) for r in chosen])
        chosen = sorted([r for r in cases if r["method"] == "ip" and r["reference_id"] == cohort["main_reference_id"] and r["schedule"] == "constant"], key=lambda r:r["scale"])
        bars("ip_weights", chosen, [str(r["scale"]) for r in chosen])
        chosen = [r for r in cases if r["method"] == "ip" and r["scale"] == .6 and r["schedule"] == "constant"]
        bars("ip_references", chosen, [r["reference_id"].replace("wikiart_", "") for r in chosen])
    fig, ax = plt.subplots(figsize=(8, 4))
    training = []
    for rank in c["training"]["ranks"]:
        pointer = read_json(work_root() / "stage2/models" / f"rank_{rank}.json")
        path = safe_path(work_root(), pointer["path"])
        logs = read_json(path / "loss.json")
        info = read_json(path / "training.json")
        losses = np.array([r["loss"] for r in logs])
        width = min(20, len(losses))
        smooth = np.convolve(losses, np.ones(width)/width, mode="valid")
        ax.plot([r["step"] for r in logs][width-1:], smooth, label=f"rank {rank}")
        training.append({"rank": rank, "steps": info["completed_steps"], "train_images": info["train_images"],
                         "trainable_parameters": info["trainable_parameters"], "elapsed_seconds": info["elapsed_seconds"],
                         "peak_allocated_mib": info["peak_allocated_mib"], "adapter_sha256": info["adapter_sha256"]})
        shutil.copyfile(path / "loss.csv", output.parent / f"loss_rank_{rank}.csv")
        shutil.copyfile(path / "training.json", output.parent / f"training_rank_{rank}.json")
    ax.set_xlabel("Шаг оптимизатора");ax.set_ylabel("MSE, скользящее среднее по 20 шагам")
    ax.legend();ax.grid(alpha=.25);fig.tight_layout()
    fig.savefig(output / "training_loss.png", dpi=150);plt.close(fig)
    write_csv(output.parent / "training_summary.csv", training)


def thumbnail(path, width=220):
    image = load_rgb(path)
    image.thumbnail((width, width))
    stream = BytesIO()
    image.save(stream, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def gallery(c, root, cohort, output, summary, rows):
    phase = summary["phase"]
    selection = read_json(root / "selection.json")["selection"] if phase == "test" else None
    expected = jobs(c, cohort, phase, selection)
    by_case = defaultdict(list)
    for job in expected:
        by_case[job["case_id"]].append(job)
    lookup = {r["case_id"]: r for r in summary["cases"]}
    photos = cohort["photos"][phase]
    style = [r for r in cohort["art"] if r["split"] == "reference"]
    original = {r["id"]: thumbnail(safe_path(work_root(), r["prepared"])) for r in photos}
    refs = {r["id"]: thumbnail(safe_path(work_root(), r["prepared"]), 140) for r in style}
    style_html = "".join(f"<figure><img src='{src}'><figcaption>{escape(key)}</figcaption></figure>" for key,src in refs.items())
    cards, blind_cards, key = [], [], []
    ordered = sorted(by_case, key=lambda x:fingerprint([2026,x]))
    for index, case_id in enumerate(ordered, 1):
        code = f"C{index:02d}"
        key.append({"code":code, "case_id":case_id, "condition":label(lookup[case_id])})
        parts = []
        first_seed = c["generation_seeds"][0]
        for job in by_case[case_id]:
            if job["seed"] != first_seed:
                continue
            record = checked_record(root, job)
            if record and record["status"] == "generated":
                result = f"<img src='{thumbnail(safe_path(root, record['output']))}'>"
            else:
                result = "<div class='missing'>Нет результата: постфильтр или незавершённый запуск</div>"
            parts.append(f"<figure><div class='pair'><img src='{original[job['photo_id']]}'>{result}</div><figcaption>{escape(job['photo_id'])}; seed {job['seed']}</figcaption></figure>")
        pictures = "".join(parts)
        reference = f"<p>Референс: {escape(lookup[case_id]['reference_id'])}</p>" if lookup[case_id]["method"]=="ip" else ""
        cards.append(f"<section><h2>{escape(label(lookup[case_id]))}</h2>{reference}<div class='grid'>{pictures}</div></section>")
        fields = "".join(f"<label>{title}<select data-code='{code}' data-field='{field}'><option value=''></option>" +
                         "".join(f"<option>{n}</option>" for n in range(1,6))+"</select></label>" for field,title in
                         (("style","Стиль"),("content","Содержание"),("composition","Композиция")))
        blind_cards.append(f"<section><h2>{code}</h2><div class='grid'>{pictures}</div><div class='ratings'>{fields}</div><label>Комментарий <input data-code='{code}' data-field='comment'></label></section>")
    css="body{font:15px system-ui;margin:24px;color:#18232c;background:#f4f6f7}h1{font-size:26px}section{background:white;padding:18px;margin:20px 0;border-radius:8px}figure{margin:8px}figcaption{font-size:12px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr))}.pair{display:flex;gap:4px}.pair img{width:48%;object-fit:contain}img{max-width:100%}.refs{display:flex;flex-wrap:wrap}.refs img{width:140px}label{margin:8px;display:inline-block}select,input,button{font:inherit;padding:5px}.missing{background:#eee;padding:12px}.toolbar{position:sticky;top:0;background:#f4f6f7;padding:12px;z-index:2}"
    def page(body, script=""):
        return "<!doctype html><html lang='ru'><meta charset='utf-8'><meta name='viewport' content='width=device-width'><title>Сравнение переноса стиля</title><style>"+css+"</style><body>"+body+script+"</body></html>"
    intro=f"<h1>Сравнение переноса стиля</h1><p>{phase}; прогон {escape(summary['study_id'])}. В каждой паре слева исходник, справа результат.</p><h2>Отложенные стилевые референсы</h2><div class='refs'>{style_html}</div>"
    (output / "gallery.html").write_text(page(intro+"".join(cards)),encoding="utf-8")
    toolbar="<div class='toolbar'><label>Оценщик <input id='rater' placeholder='имя или код'></label><button onclick='downloadRatings()'>Скачать оценки CSV</button></div>"
    instructions="<p>Стиль: 1 — не соответствует референсам, 5 — хорошо передаёт палитру, фактуру и мазки. Содержание и композиция: 1 — утрачены, 5 — сохранены. Оцените конфигурацию по совокупности показанных сцен. Незаполненные поля остаются пустыми.</p>"
    script="""<script>
const storageKey='ratings-"""+summary["study_id"]+"-"+phase+"""';
let saved=JSON.parse(localStorage.getItem(storageKey)||'{}');
document.querySelectorAll('[data-code]').forEach(el=>{
const k=el.dataset.code+':'+el.dataset.field;el.value=saved[k]||'';
el.addEventListener('change',()=>{saved[k]=el.value;localStorage.setItem(storageKey,JSON.stringify(saved));});});
function downloadRatings(){
const codes=[...new Set([...document.querySelectorAll('[data-code]')].map(e=>e.dataset.code))];
const quote=s=>'"'+String(s||'').replaceAll('"','""')+'"';
let rows=[['rater','code','style','content','composition','comment']];
for(const code of codes) rows.push([document.getElementById('rater').value,code,...['style','content','composition','comment'].map(f=>saved[code+':'+f]||'')]);
const blob=new Blob(['\\ufeff'+rows.map(r=>r.map(quote).join(',')).join('\\n')],{type:'text/csv;charset=utf-8'});
const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='style_ratings.csv';a.click();URL.revokeObjectURL(a.href);
}</script>"""
    (output / "blind_review.html").write_text(page(toolbar+intro+instructions+"".join(blind_cards),script),encoding="utf-8")
    write_csv(output / "review_key.csv",key)


def build(c, phase):
    root, study, cohort, folder, summary, rows = materials(c,phase)
    output=work_root()/"stage2/delivery"/study["study_id"]/phase
    figures=output/"figures";figures.mkdir(parents=True,exist_ok=True)
    for filename in ("summary.json","metrics.csv","paired_comparisons.json"):
        shutil.copyfile(folder/filename,output/filename)
    shutil.copyfile(root/"study.json",output/"study.json")
    if (root/"selection.json").exists():
        shutil.copyfile(root/"selection.json",output/"selection.json")
    charts(c,root,cohort,figures,summary,rows)
    gallery(c,root,cohort,output,summary,rows)
    write_json(output/"manifest.json",{p.relative_to(output).as_posix():file_sha(p) for p in output.rglob("*") if p.is_file() and p.name!="manifest.json"})
    print(f"Analysis materials: {output}",flush=True)
    return output
