"""Artigo no formato SBC (LaTeX) gerado das mesmas evidencias do relatorio final.

Le os valores com as funcoes do relatorio, converte as tabelas Markdown em tabelas LaTeX,
copia as figuras para uma pasta autocontida e compila o PDF se houver pdflatex instalado.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

from .configuracao import carregar_config
from .relatorio import substituicoes_t1
from .relatorio_final import substituicoes_t2

# Figura usada no artigo -> pasta de origem (chave das substituicoes que aponta para ela).
FIGURAS = {
    "figuras": ["distribuicoes.png", "exemplos_treino.png", "erros_vencedor.png"],
    "ilustracoes": ["metodo_hsv.png", "metodo_lbp.png", "metodo_hog.png", "fluxo_classificacao.png"],
    "figuras_t2": [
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
    ],
}
# Valores repetidos no abstract em ingles, com ponto decimal.
EM_INGLES = ("f1_cnn", "f1_combinado", "f1_lbp", "f1_mobilenet", "gen_nova_cnn3")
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
    config_t1 = carregar_config(config["t1_config"])
    report_dir = Path(config["report_dir"])
    raw = substituicoes_t1(config_t1, report_dir)
    raw.update(substituicoes_t2(config, report_dir))
    for key in ("c", "val_f1", "val_f1_combinado"):
        raw[key] = raw[key].replace(".", ",")
    values = {}
    for key, value in raw.items():
        text = str(value)
        values[key] = tabela_latex(text) if text.startswith("| ") else escapar(text)
    for key in EM_INGLES:
        values[f"en_{key}"] = values[key].replace(",", ".")
    values["n_total_en"] = values["n_total"].replace(".", ",")
    values["manifesto_curto"] = raw["manifest_hash"][:16]
    return raw, values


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
    directory = Path(config.get("article_dir", "relatorios/artigo"))
    raw, values = substituicoes_artigo(config)
    report_dir = Path(config["report_dir"])
    figures = directory / "figuras"
    figures.mkdir(parents=True, exist_ok=True)
    for key, names in FIGURAS.items():
        for name in names:
            shutil.copy2(report_dir / raw[key] / name, figures / name)
    content = preencher_tex(directory / "modelo.tex", values)
    (directory / "artigo.tex").write_text(content, encoding="utf-8")
    pdf = compilar(directory)
    print(f"Artigo: {directory / 'artigo.tex'}" + (f" e {pdf}" if pdf else ""))
