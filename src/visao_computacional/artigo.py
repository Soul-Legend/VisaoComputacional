"""Artigo no formato SBC (LaTeX) gerado das evidencias congeladas do T1 e do T2.

Le os numeros dos arquivos de resultados, monta as tabelas, preenche os marcadores de
relatorios/artigo/modelo.tex, copia as figuras para uma pasta autocontida e compila o PDF
se houver pdflatex instalado. O texto interpretativo fica no modelo.
"""

import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd

from .comparacao import NOMES
from .configuracao import carregar_config
from .dados import carregar_manifesto
from .visualizacao import DESCRITORES, resultados_verificados

FIGURAS_T1 = ["distribuicoes.png", "exemplos_treino.png", "erros_vencedor.png"]
ILUSTRACOES = ["metodo_hsv.png", "metodo_lbp.png", "metodo_hog.png", "fluxo_classificacao.png"]
FIGURAS_T2 = [
    "arquitetura_cnn.png",
    "aumento.png",
    "curvas_treino.png",
    "mapas_cnn.png",
    "comparacao_ic.png",
    "confusao_comparada.png",
    "clima_comparado.png",
    "generalizacao.png",
    "discordancias.png",
    "erros_cnn.png",
    "gradcam.png",
]
CATEGORIAS = {
    "sombra": "Sombra forte",
    "chuva": "Chuva ou reflexo",
    "oclusao": "Oclusão por vegetação ou objeto",
    "parcial": "Veículo parcial ou na borda",
    "escuro": "Baixa iluminação",
    "perspectiva": "Perspectiva ou vaga vizinha",
    "rotulo": "Rótulo duvidoso",
    "sem_causa": "Sem causa aparente",
}
# Valores repetidos no abstract em ingles, com ponto decimal.
EM_INGLES = ("f1_cnn", "f1_combinado", "f1_mobilenet", "gen_nova_cnn3")
ESPECIAIS = {
    "\\": r"\textbackslash{}",
    "&": r"\&",
    "%": r"\%",
    "$": r"\$",
    "#": r"\#",
    "_": r"\_",
    "−": r"$-$",  # sinal de menos tipografico, sem suporte no inputenc
}
MARCADOR = re.compile(r"\{\{\w+\}\}")  # nomes de marcadores; ignora \graphicspath{{figuras/}}


# ---------------------------------------------------------------- formatacao


def tabela(headers, rows):
    """Tabela Markdown simples; `tabela_latex` a converte para o artigo."""
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    lines.extend("| " + " | ".join(str(v) for v in row) + " |" for row in rows)
    return "\n".join(lines)


def br(value, digits=3):
    """Numero com virgula decimal, como no restante do texto em portugues."""
    return f"{value:.{digits}f}".replace(".", ",")


def pct(value, digits=1):
    return f"{100 * value:.{digits}f}%".replace(".", ",")


def milhar(value):
    return f"{int(value):,}".replace(",", ".")


def intervalo(row, prefix="f1"):
    return f"[{br(row[f'{prefix}_low'])}; {br(row[f'{prefix}_high'])}]"


def p_mcnemar(p):
    return "< 0,0001" if p < 1e-4 else br(p, 4)


# ---------------------------------------------------------------- valores do T1


def valores_t1(config):
    """Dados, auditoria e escolha do T1 lidos das evidencias congeladas."""
    evaluation = resultados_verificados(config)
    metrics = Path(config["results_dir"]) / "metricas"
    audit = json.loads((metrics / "auditoria.json").read_text(encoding="utf-8"))
    freeze = json.loads((metrics / "congelamento.json").read_text(encoding="utf-8"))
    frame = carregar_manifesto(config)
    counts = frame.groupby(["split", "label"]).size().unstack(fill_value=0)
    models = {m["descriptor"]: m for m in freeze["models"]}
    winner = freeze["selected"]
    test = frame[frame.split == "teste"]
    r = {
        "n_total": milhar(len(frame)),
        "n_teste": milhar(counts.loc["teste"].sum()),
        "vencedor": DESCRITORES[winner],
        "c": f"{models[winner]['C']:g}".replace(".", ","),
        "val_f1": br(models[winner]["validation_f1_macro"], 4),
        "val_f1_combinado": br(models["combinado"]["validation_f1_macro"], 4),
        "conflitos": str(audit["conflicting_labels"]),
        "ilegíveis": str(audit["unreadable"]),
        "manifest_hash": audit["manifest_sha256"],
        "ambiente": evaluation["provenance"]["platform"],
        "ocupadas_validacao": pct(frame[frame.split == "validacao"].label.mean()),
        "ocupadas_teste": pct(test.label.mean()),
        "rainy_teste": pct(test.weather.eq("RAINY").mean()),
        "sobreposicao_camera": str(audit["overlap_selected"]["camera"]["treino/teste"]),
        "sobreposicao_slot": str(audit["overlap_selected"]["slot"]["treino/teste"]),
    }
    r["tabela_dados"] = tabela(
        ["Partição", "Livre", "Ocupada", "Total"],
        [
            [s, counts.loc[s, 0], counts.loc[s, 1], counts.loc[s].sum()]
            for s in ("treino", "validacao", "teste")
        ],
    )
    return r


# ---------------------------------------------------------------- valores do T2


def valores_t2(config, config_t1):
    """Selecao, teste, custo, clima e generalizacao das redes, comparados ao T1."""
    base = Path(config["results_dir"])
    metrics = base / "metricas"
    t1_base = Path(config_t1["results_dir"])
    read_json = lambda path: json.loads(Path(path).read_text(encoding="utf-8"))
    freeze, evaluation = read_json(metrics / "congelamento.json"), read_json(metrics / "avaliacao.json")
    comparison = read_json(metrics / "comparacao.json")
    t1_freeze = read_json(t1_base / "metricas/congelamento.json")
    selection = pd.read_csv(metrics / "selecao.csv")
    test = pd.read_csv(metrics / "teste.csv").set_index("model")
    summary = pd.read_csv(metrics / "comparacao.csv").set_index("model")
    pairs = pd.read_csv(metrics / "pares.csv")
    climate = pd.read_csv(metrics / "clima_comparado.csv")
    overlap = pd.read_csv(metrics / "sobreposicao_erros.csv").set_index("classico")
    t1_test = pd.read_csv(t1_base / "metricas/teste.csv").set_index("descriptor")
    primary, extension = freeze["primary"], freeze["extension"]
    runs = freeze["runs"]
    r = {}

    # Linha de base classica: melhor C de cada representacao na validacao do T1.
    r["tabela_selecao_classica"] = tabela(
        ["Representação", "Dimensão", "C escolhido", "F1 macro val.", "Ajuste (s)"],
        [
            [
                NOMES[model["descriptor"]].replace(" + SVM", ""),
                milhar(model["dimension"]),
                f"{model['C']:g}".replace(".", ","),
                br(model["validation_f1_macro"], 4),
                br(model["training_seconds"], 3),
            ]
            for model in t1_freeze["models"]
        ],
    )

    # Selecao e treino das redes
    chosen = selection.set_index("augmentation")
    r["aumento_escolhido"] = "com aumento" if freeze["augmentation"] == "com" else "sem aumento"
    for option in ("sem", "com"):
        r[f"val_f1_{option}"] = br(chosen.loc[option, "validation_f1_macro"], 4)
    r["tabela_selecao"] = tabela(
        ["Configuração", "Época salva", "Épocas rodadas", "F1 macro val.", "Perda val.", "Treino (min)"],
        [
            [
                "CNN-3 " + ("com aumento" if row.augmentation == "com" else "sem aumento"),
                int(row.best_epoch),
                int(row.epochs_run),
                br(row.validation_f1_macro, 4),
                br(row.validation_loss, 4),
                br(row.training_seconds / 60, 1),
            ]
            for row in selection.itertuples()
        ],
    )
    mobile = runs[extension]
    r["val_f1_mobilenet"] = br(mobile["best"]["val_f1_macro"], 4)
    r["epoca_mobilenet"] = str(mobile["best_epoch"])
    r["parametros_cnn"] = milhar(runs[primary]["parameters"])
    r["parametros_mobilenet"] = milhar(mobile["parameters"])
    r["val_f1_sementes"] = "; ".join(br(runs[s]["best"]["val_f1_macro"], 4) for s in freeze["seeds"])

    # Teste principal
    for key, model in (
        ("cnn", "cnn3"),
        ("mobilenet", "mobilenet"),
        ("lbp", "lbp"),
        ("combinado", "combinado"),
    ):
        r[f"f1_{key}"] = br(summary.loc[model, "f1_macro"], 4)
        r[f"ic_{key}"] = intervalo(summary.loc[model])
    seed_f1 = test.loc[freeze["seeds"], "f1_macro"]
    r["f1_sementes_media"] = br(seed_f1.mean(), 4)
    r["f1_sementes_dp"] = br(seed_f1.std(ddof=1), 4)
    r["tabela_comparacao"] = tabela(
        ["Modelo", "Abordagem", "Acurácia", "F1 macro", "IC 95% do F1 macro"],
        [
            [
                NOMES[key],
                "Clássica" if key in t1_test.index else "Rede neural",
                br(row.accuracy, 4),
                br(row.f1_macro, 4),
                "—" if key == "majoritario" else intervalo(row),
            ]
            for key, row in summary.loc[
                ["majoritario", "hsv", "hog", "lbp", "combinado", "cnn3", "cnn3_s43", "cnn3_s44", "mobilenet"]
            ].iterrows()
        ],
    )
    pair_names = {
        ("cnn3", "lbp"): "CNN-3 − LBP",
        ("cnn3", "combinado"): "CNN-3 − HSV+LBP+HOG",
        ("mobilenet", "cnn3"): "MobileNetV2 − CNN-3",
        ("mobilenet", "combinado"): "MobileNetV2 − HSV+LBP+HOG",
    }
    r["tabela_pares"] = tabela(
        ["Comparação", "Diferença de F1 macro", "IC 95%", "Só A acerta", "Só B acerta", "p (McNemar)"],
        [
            [
                pair_names[(row.a, row.b)],
                br(row.f1_diff, 4),
                f"[{br(row.diff_low, 4)}; {br(row.diff_high, 4)}]",
                row.only_a_correct,
                row.only_b_correct,
                p_mcnemar(row.mcnemar_p),
            ]
            for row in pairs.itertuples()
        ],
    )
    for row in pairs.itertuples():
        tag = f"{row.a}_{row.b}"
        r[f"diff_{tag}"] = br(row.f1_diff, 4)
        r[f"diff_ic_{tag}"] = f"[{br(row.diff_low, 4)}; {br(row.diff_high, 4)}]"
        r[f"so_a_{tag}"] = str(row.only_a_correct)
        r[f"so_b_{tag}"] = str(row.only_b_correct)
        r[f"p_{tag}"] = p_mcnemar(row.mcnemar_p)
    r["clusters"] = str(comparison["clusters"])
    r["reamostragens"] = milhar(comparison["resamples"])

    # Desempenho por classe e erros da CNN-3
    class_rows = []
    for key in ("lbp", "combinado", "cnn3", "mobilenet"):
        source = (
            t1_test.loc[key] if key in t1_test.index else test.loc[primary if key == "cnn3" else extension]
        )
        fields = (
            "precision_livre",
            "recall_livre",
            "f1_livre",
            "precision_ocupada",
            "recall_ocupada",
            "f1_ocupada",
        )
        class_rows.append([NOMES[key], *[br(source[k]) for k in fields]])
    r["tabela_classes"] = tabela(
        ["Modelo", "P livre", "R livre", "F1 livre", "P ocup.", "R ocup.", "F1 ocup."], class_rows
    )
    cnn_pred = pd.read_csv(base / "predicoes" / f"{primary}.csv")
    r["cnn_ocupada_livre"] = str(int(((cnn_pred.label == 1) & (cnn_pred.predicted == 0)).sum()))
    r["cnn_livre_ocupada"] = str(int(((cnn_pred.label == 0) & (cnn_pred.predicted == 1)).sum()))
    r["cnn_erros"] = str(int((cnn_pred.label != cnn_pred.predicted).sum()))
    alternative = test.loc[[n for n in selection.run if n != primary]]
    r["f1_alternativa"] = br(alternative.f1_macro.iloc[0], 4)
    r["recall_ocupada_cnn"] = br(test.loc[primary, "recall_ocupada"], 4)
    r["recall_livre_cnn"] = br(test.loc[primary, "recall_livre"], 4)

    # Custo
    t1_processed = Path(config_t1["processed_dir"])
    images_meta = read_json(Path(config["processed_dir"]) / "imagens.json")
    cost_rows = []
    for key in ("lbp", "combinado"):
        meta = read_json(t1_processed / f"{key}.json")
        row = t1_test.loc[key]
        cost_rows.append(
            [
                NOMES[key],
                milhar(row.dimension),
                br(meta["extraction_seconds"]["treino"], 1),
                br(row.training_seconds, 3),
                br(row.extraction_ms_per_image, 3),
                br(row.inference_ms_per_image, 4),
                br(row.extraction_ms_per_image + row.inference_ms_per_image, 3),
            ]
        )
    for key, run in (("cnn3", primary), ("mobilenet", extension)):
        row = test.loc[run]
        cost_rows.append(
            [
                NOMES[key],
                milhar(row.parameters),
                br(images_meta["read_seconds"]["treino"], 1),
                br(row.training_seconds, 0),
                br(row.preparation_ms_per_image, 3),
                br(row.inference_ms_per_image, 3),
                br(row.preparation_ms_per_image + row.inference_ms_per_image, 3),
            ]
        )
    r["tabela_custo"] = tabela(
        [
            "Modelo",
            "Dim./parâm.",
            "Preparo treino (s)",
            "Ajuste (s)",
            "Preparo ms/img",
            "Predição ms/img",
            "Total ms/img",
        ],
        cost_rows,
    )
    r["treino_cnn_min"] = br(test.loc[primary, "training_seconds"] / 60, 1)
    r["treino_mobilenet_min"] = br(test.loc[extension, "training_seconds"] / 60, 1)
    r["treino_lbp_s"] = br(t1_test.loc["lbp", "training_seconds"], 3)
    r["treino_combinado_s"] = br(t1_test.loc["combinado", "training_seconds"], 2)
    total_t1 = lambda key: (
        t1_test.loc[key, "extraction_ms_per_image"] + t1_test.loc[key, "inference_ms_per_image"]
    )
    r["total_cnn_ms"] = br(
        test.loc[primary, "preparation_ms_per_image"] + test.loc[primary, "inference_ms_per_image"]
    )
    r["total_lbp_ms"] = br(total_t1("lbp"))
    r["total_comb_ms"] = br(total_t1("combinado"))

    # Clima
    weathers = ["SUNNY", "OVERCAST", "RAINY"]
    pivot = climate.set_index(["weather", "model"])
    r["tabela_clima"] = tabela(
        ["Clima", "N (livre/ocup.)", "LBP", "HSV+LBP+HOG", "CNN-3", "MobileNetV2"],
        [
            [
                w,
                (
                    f"{int(pivot.loc[(w, 'cnn3'), 'n'])} ({int(pivot.loc[(w, 'cnn3'), 'n_livre'])}/"
                    f"{int(pivot.loc[(w, 'cnn3'), 'n_ocupada'])})"
                ),
                *[br(pivot.loc[(w, k), "f1_macro"]) for k in ("lbp", "combinado", "cnn3", "mobilenet")],
            ]
            for w in weathers
        ],
    )
    for w in weathers:
        for k in ("lbp", "combinado", "cnn3", "mobilenet"):
            r[f"clima_{k}_{w.lower()}"] = br(pivot.loc[(w, k), "f1_macro"])
            r[f"clima_ic_{k}_{w.lower()}"] = intervalo(pivot.loc[(w, k)])

    # Sobreposicao de erros entre a CNN-3 e o LBP
    row = overlap.loc["lbp"]
    for field in ("ambos_corretos", "so_cnn_errou", "so_classico_errou", "ambos_erraram"):
        r[f"{field}_lbp"] = str(int(row[field]))

    # Generalizacao para camera nova
    pooled = pd.read_csv(metrics / "generalizacao.csv").set_index("model")
    per_camera = pd.read_csv(metrics / "generalizacao_cameras.csv")
    loco_pairs = pd.read_csv(metrics / "generalizacao_pares.csv").set_index("b")
    r["tabela_generalizacao"] = tabela(
        ["Modelo", "F1 câmera vista", "F1 câmera nova", "IC 95% (nova)", "Diferença", "IC 95% da diferença"],
        [
            [
                NOMES[k],
                br(row.f1_vista, 4),
                br(row.f1_nova, 4),
                f"[{br(row.f1_nova_low)}; {br(row.f1_nova_high)}]",
                br(row["diff"], 4),
                f"[{br(row.diff_low, 4)}; {br(row.diff_high, 4)}]",
            ]
            for k, row in pooled.loc[["lbp", "combinado", "cnn3"]].iterrows()
        ],
    )
    for k, row in pooled.iterrows():
        r[f"gen_vista_{k}"] = br(row.f1_vista, 4)
        r[f"gen_nova_{k}"] = br(row.f1_nova, 4)
        r[f"gen_diff_ic_{k}"] = f"[{br(row.diff_low, 4)}; {br(row.diff_high, 4)}]"
        r[f"gen_queda_{k}"] = br(-row["diff"], 4)
    for other, row in loco_pairs.iterrows():
        r[f"gen_par_{other}"] = br(row.f1_diff, 4)
        r[f"gen_par_ic_{other}"] = f"[{br(row.diff_low, 4)}; {br(row.diff_high, 4)}]"
        r[f"gen_par_p_{other}"] = p_mcnemar(row.mcnemar_p)
    cnn_cameras = per_camera[per_camera.model == "cnn3"]
    worst = cnn_cameras.sort_values("f1_nova").iloc[0]
    r["gen_pior_cnn3"] = f"câmera {int(worst.camera)} (F1 macro {br(worst.f1_nova)}, n={int(worst.n)})"
    r["gen_quedas_cnn3"] = str(int((cnn_cameras.f1_vista > cnn_cameras.f1_nova).sum()))
    new_camera = pd.read_csv(base / "generalizacao/predicoes_camera_nova.csv", dtype={"id": str})
    seen_lbp = pd.read_csv(t1_base / "predicoes/lbp.csv", dtype={"id": str})
    same = (
        new_camera.pred_lbp.to_numpy() == seen_lbp.set_index("id").loc[new_camera.id, "predicted"].to_numpy()
    )
    r["gen_lbp_iguais"] = f"{milhar(same.sum())} das {milhar(len(same))}"

    r["versao_torch"] = evaluation["provenance"]["versions"]["torch"]
    r.update(valores_anotacao(config, config_t1))
    return r


def valores_anotacao(config, config_t1):
    """Cruza as categorias atribuidas as cegas com os erros de cada modelo."""
    folder = Path(config["results_dir"]) / "anotacao"
    items = pd.read_csv(folder / "itens.csv", dtype={"id": str})
    notes = pd.read_csv(folder / "anotacao_erros.csv")
    data = items.merge(notes, on="item", validate="one_to_one")
    freeze = json.loads(
        (Path(config["results_dir"]) / "metricas/congelamento.json").read_text(encoding="utf-8")
    )
    predictions = Path(config["results_dir"]) / "predicoes" / f"{freeze['primary']}.csv"
    cnn = pd.read_csv(predictions, dtype={"id": str}).set_index("id")
    lbp = pd.read_csv(Path(config_t1["results_dir"]) / "predicoes/lbp.csv", dtype={"id": str}).set_index("id")
    data["erro_cnn"] = cnn.loc[data.id, "predicted"].to_numpy() != data.label.to_numpy()
    data["erro_lbp"] = lbp.loc[data.id, "predicted"].to_numpy() != data.label.to_numpy()
    data.to_csv(Path(config["results_dir"]) / "metricas/anotacao_erros_cruzada.csv", index=False)
    rows, counts = [], {}
    for key, name in CATEGORIAS.items():
        group = data[data.categoria == key]
        lbp_errors, cnn_errors = int(group.erro_lbp.sum()), int(group.erro_cnn.sum())
        rows.append(
            [
                name,
                lbp_errors,
                pct(lbp_errors / max(data.erro_lbp.sum(), 1), 0),
                cnn_errors,
                pct(cnn_errors / max(data.erro_cnn.sum(), 1), 0),
            ]
        )
        counts[f"anot_{key}_lbp"], counts[f"anot_{key}_cnn"] = str(lbp_errors), str(cnn_errors)
    rows.append(["Total", int(data.erro_lbp.sum()), "100%", int(data.erro_cnn.sum()), "100%"])
    return {
        **counts,
        "tabela_anotacao": tabela(["Categoria", "Erros LBP", "% LBP", "Erros CNN-3", "% CNN-3"], rows),
        "anotacao_itens": str(len(data)),
    }


# ---------------------------------------------------------------- LaTeX


def escapar(text):
    """Escapa os caracteres que o LaTeX interpretaria como comandos."""
    escaped = "".join(ESPECIAIS.get(char, char) for char in str(text))
    # Numero negativo ("-0,0036", "[-0,01; ..."): sinal de menos em vez de hifen.
    return re.sub(r"(?<![\w$])-(?=\d)", r"$-$", escaped)


def tabela_latex(markdown):
    """Converte uma tabela Markdown simples (como as de `tabela`) em tabular com booktabs."""
    rows = [
        [cell.strip() for cell in line.strip().strip("|").split("|")]
        for line in markdown.strip().splitlines()
        if not set(line.replace("|", "").strip()) <= set("- ")
    ]
    header, body = rows[0], rows[1:]
    size = r"\footnotesize" if len(header) >= 6 else r"\small"
    lines = [
        # Reduz a tabela so quando ela passa da largura do texto.
        "{" + size + r"\setlength{\tabcolsep}{4pt}",
        r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{%",
        r"\begin{tabular}{l" + "c" * (len(header) - 1) + "}",
        r"\toprule",
        " & ".join(escapar(cell) for cell in header) + r" \\",
        r"\midrule",
        *(" & ".join(escapar(cell) for cell in row) + r" \\" for row in body),
        r"\bottomrule",
        r"\end{tabular}}}",
    ]
    return "\n".join(lines)


def substituicoes_artigo(config):
    """Valores do T1 e do T2, ja escapados para LaTeX, indexados pelo nome do marcador."""
    config_t1 = carregar_config(config["t1_config"])
    raw = {**valores_t1(config_t1), **valores_t2(config, config_t1)}
    values = {}
    for key, value in raw.items():
        text = str(value)
        values[key] = tabela_latex(text) if text.startswith("| ") else escapar(text)
    for key in EM_INGLES:
        values[f"en_{key}"] = values[key].replace(",", ".")
    values["n_total_en"] = values["n_total"].replace(".", ",")
    values["manifesto_curto"] = raw["manifest_hash"][:16]
    return values


def preencher_tex(template, values):
    content = Path(template).read_text(encoding="utf-8")
    for key, value in values.items():
        content = content.replace("{{" + key + "}}", value)
    missing = MARCADOR.findall(content)
    if missing:
        raise ValueError(f"Marcadores do artigo nao preenchidos: {sorted(set(missing))}")
    return content


def ferramenta(name):
    """Procura no PATH e na instalacao padrao do MiKTeX por usuario (PATH so muda em novos terminais)."""
    found = shutil.which(name)
    miktex = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs/MiKTeX/miktex/bin/x64" / f"{name}.exe"
    return found or (str(miktex) if miktex.exists() else None)


def compilar(directory, name="artigo"):
    """pdflatex + bibtex + passagens ate estabilizar as referencias; retorna o PDF ou None."""
    pdflatex, bibtex = ferramenta("pdflatex"), ferramenta("bibtex")
    if pdflatex is None or bibtex is None:
        print("pdflatex/bibtex nao encontrados; gere o PDF com o .tex e os arquivos da pasta")
        return None
    run = lambda *cmd: subprocess.run(cmd, cwd=directory, check=True, capture_output=True)
    latex = (pdflatex, "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex")
    run(*latex)
    run(bibtex, name)
    for _ in range(3):
        run(*latex)
        log = (Path(directory) / f"{name}.log").read_text(encoding="latin-1")
        if "Rerun to get" not in log:
            break
    for suffix in (".aux", ".bbl", ".blg", ".out", ".log"):
        (Path(directory) / f"{name}{suffix}").unlink(missing_ok=True)
    return Path(directory) / f"{name}.pdf"


def artigo(config):
    directory = Path(config["article_dir"])
    config_t1 = carregar_config(config["t1_config"])
    sources = {
        Path(config_t1["results_dir"]) / "figuras": FIGURAS_T1,
        Path(config["project_root"]) / "docs/imagens": ILUSTRACOES,
        Path(config["results_dir"]) / "figuras": FIGURAS_T2,
    }
    figures = directory / "figuras"
    figures.mkdir(parents=True, exist_ok=True)
    for folder, names in sources.items():
        for name in names:
            shutil.copy2(folder / name, figures / name)
    content = preencher_tex(directory / "modelo.tex", substituicoes_artigo(config))
    (directory / "artigo.tex").write_text(content, encoding="utf-8")
    pdf = compilar(directory)
    print(f"Artigo: {directory / 'artigo.tex'}" + (f" e {pdf}" if pdf else ""))
