"""Conversoes usadas para gerar o artigo LaTeX a partir das mesmas tabelas do relatorio."""

import pytest

from visao_computacional.artigo import escapar, preencher_tex, tabela_latex
from visao_computacional.relatorio import tabela


def test_escapar_trata_caracteres_especiais_e_negativos():
    assert escapar("97,0% & a_b") == r"97,0\% \& a\_b"
    assert escapar("[-0,0086; 0,0012]") == "[$-$0,0086; 0,0012]"
    assert escapar("CNN-3 e Windows-11") == "CNN-3 e Windows-11"
    assert escapar("CNN-3 − LBP") == "CNN-3 $-$ LBP"


def test_tabela_latex_preserva_linhas_e_colunas():
    latex = tabela_latex(tabela(["Modelo", "F1", "IC 95%"], [["CNN-3", "0,98", "[0,97; 0,99]"]]))
    assert r"\begin{tabular}{lcc}" in latex
    assert r"Modelo & F1 & IC 95\% \\" in latex
    assert r"CNN-3 & 0,98 & [0,97; 0,99] \\" in latex
    assert latex.count(r"\toprule") == latex.count(r"\bottomrule") == 1


def test_preencher_tex_exige_todos_os_marcadores(tmp_path):
    template = tmp_path / "modelo.tex"
    template.write_text(r"\graphicspath{{figuras/}} F1 {{f1}} e {{ic}}", encoding="utf-8")
    assert preencher_tex(template, {"f1": "0,98", "ic": "x"}).endswith("F1 0,98 e x")
    with pytest.raises(ValueError, match="ic"):
        preencher_tex(template, {"f1": "0,98"})
