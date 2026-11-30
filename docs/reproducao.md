# Reprodução

## Instalação

Python 3.11+; o experimento publicado usa Python 3.12. Execute na raiz do repositório.
No Windows, os exemplos usam diretamente o Python do ambiente, sem exigir ativação.

```powershell
git clone https://github.com/Soul-Legend/VisaoComputacional.git
cd VisaoComputacional
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements-lock.txt
.venv\Scripts\python -m pip install --no-deps -e .
```

Para desenvolvimento sem reproduzir as versões exatas:

```powershell
.venv\Scripts\python -m pip install -e ".[dev,cnn]"
```

Linux/macOS: substitua `.venv\Scripts\python` por `.venv/bin/python`.
O arquivo de versões foi capturado em Windows/Python 3.12; instalações em outras plataformas
podem precisar resolver as dependências de `pyproject.toml` em vez de usar o lock literal.

## Dados oficiais e manifesto publicado

```powershell
.venv\Scripts\python -m visao_computacional.cli baixar
```

O comando baixa cerca de 450 MB da release dos autores e extrai os recortes (144.965 arquivos).
Reserve espaço para o ZIP, imagens extraídas, caches e ambiente (aproximadamente 3 GB).
O ZIP é mantido para auditoria eficiente e sua identidade consta em `aquisicao.json`.
Se o download for interrompido, o arquivo `.part` não é tratado como concluído.

**O manifesto publicado já está congelado.** Depois do download, use esse manifesto diretamente
para reproduzir extração e treinamento. `preparar` recusa sobrescrevê-lo.

Para auditar e reconstruir tudo em um estudo separado, copie `configs/t1.yaml` para
`configs/reproducao.yaml` e altere os caminhos:

```yaml
manifest: data/manifests/reproducao.csv
processed_dir: data/processed/reproducao
models_dir: modelos/reproducao
results_dir: resultados/reproducao
```

Mantenha todos os demais parâmetros e `data_root`. Execute:

```powershell
.venv\Scripts\python -m visao_computacional.cli --config configs/reproducao.yaml preparar
```

O hash do novo manifesto deve coincidir com o de `resultados/t1/metricas/auditoria.json`.
Como a amostragem ordena os caminhos e fixa a semente, a ordem das listas não altera a seleção.
Mudanças em versões, bytes do arquivo ou algoritmo exigem verificar novamente essa identidade.

## Experimento completo em diretórios separados

Os comandos abaixo usam `configs/reproducao.yaml` para preservar os resultados publicados.

```powershell
.venv\Scripts\python -m visao_computacional.cli --config configs/reproducao.yaml explorar
.venv\Scripts\python -m visao_computacional.cli --config configs/reproducao.yaml extrair
.venv\Scripts\python -m visao_computacional.cli --config configs/reproducao.yaml treinar
.venv\Scripts\python -m visao_computacional.cli --config configs/reproducao.yaml avaliar
.venv\Scripts\python -m visao_computacional.cli --config configs/reproducao.yaml figuras
```

`extrair` reaproveita somente caches com assinatura e hash compatíveis. O manifesto, os modelos
congelados e a abertura do teste têm proteção contra sobrescrita. Para outro estudo, escolha
outros diretórios; não apague o marcador do teste para ajustar modelos à mesma avaliação.
Se uma avaliação falhar depois de abrir o teste, preserve o registro da falha e investigue-a;
a proteção é deliberadamente conservadora e exige outro diretório para uma recuperação documentada.

## Verificações

```powershell
.venv\Scripts\python -m pytest -q
.venv\Scripts\python -m ruff check src tests
.venv\Scripts\python -m ruff format --check src tests
```

Os testes de integração usam imagens sintéticas temporárias para verificar o pipeline e as
proteções. Os resultados científicos em `resultados/t1/` vêm exclusivamente do dataset real.
Métricas devem coincidir com as predições; tempos e bytes de modelos podem variar entre execuções.
O manifesto deve ser o mesmo para a comparação com a CNN no T2.

## Figuras dos métodos

Para recriar as figuras didáticas de HSV, LBP e HOG com imagens de treino, execute
`.venv\Scripts\python -m visao_computacional.cli ilustracoes` antes de gerar o artigo.
Veja [a explicação das figuras](metodos.md). Essas imagens ficam em `docs/imagens/`,
separadas das figuras de resultados, e sua geração não reabre o teste.

## T2: redes neurais e artigo

O T2 usa o mesmo manifesto, os mesmos dados brutos e as predições congeladas do T1.
`requirements-lock.txt` já inclui o PyTorch para CPU usado no experimento (torch 2.15.0 e
torchvision 0.29.2), baixado do índice `https://download.pytorch.org/whl/cpu`. Os pesos ImageNet da MobileNetV2
são baixados pelo torchvision (`mobilenet_v2-b0353104.pth`) na primeira execução.
As etapas usam `configs/t2.yaml` por padrão, na ordem abaixo:

```powershell
.venv\Scripts\python -m visao_computacional.cli imagens
.venv\Scripts\python -m visao_computacional.cli redes-treinar
.venv\Scripts\python -m visao_computacional.cli redes-avaliar
.venv\Scripts\python -m visao_computacional.cli generalizacao
.venv\Scripts\python -m visao_computacional.cli comparar
.venv\Scripts\python -m visao_computacional.cli redes-figuras
.venv\Scripts\python -m visao_computacional.cli artigo
```

- `imagens` lê os 10.000 recortes uma vez (128 × 128, RGB) e mede o tempo de preparo.
- `redes-treinar` escolhe pela validação entre CNN-3 sem e com aumento, treina as sementes
  extras e a MobileNetV2 e congela tudo. Leva cerca de 1h30 em CPU de 8 núcleos.
  Rodadas já salvas são reaproveitadas após verificação do hash, o que permite retomar.
- `redes-avaliar` abre o teste uma única vez e recusa repetir a operação.
- `generalizacao` treina, para cada uma das 9 câmeras, SVMs e CNN-3 sem aquela câmera
  (cerca de 1h em CPU). Dobras concluídas são reaproveitadas.
- `comparar` calcula intervalos por bootstrap agrupado por captura e testes pareados.
- `redes-figuras` gera as figuras e as montagens para a anotação cega dos erros em
  `resultados/t2/anotacao/`. As categorias atribuídas ficam em
  `resultados/t2/anotacao/anotacao_erros.csv`, e as regras da anotação, em `anotacao_regras.md`, na mesma pasta.
- `artigo` gera o relatório final, um artigo no formato da SBC: preenche `relatorios/artigo/modelo.tex`,
  copia as figuras para `relatorios/artigo/figuras/` e escreve `artigo.tex`. Se houver LaTeX
  instalado (testado com MiKTeX 26.5, pdflatex + bibtex), compila também `artigo.pdf`. A pasta
  é autocontida: `artigo.tex`, `referencias.bib`, `sbc-template.sty`, `sbc.bst` e `figuras/`
  bastam para compilar em outra máquina ou no Overleaf. No Windows, o MiKTeX pode ser instalado
  com `winget install --id MiKTeX.MiKTeX -e --scope user`; habilite a instalação automática de
  pacotes com `initexmf --set-config-value=[MPM]AutoInstall=1` e atualize os pacotes com
  `miktex packages update` antes da primeira compilação.

Com a mesma semente, as mesmas 8 threads e a mesma máquina, os pesos se repetem; em outro
processador ou com outra versão do PyTorch, pequenas diferenças numéricas são esperadas.
Para um estudo independente, copie `configs/t2.yaml` e troque `processed_dir`, `models_dir`,
`results_dir` e `article_dir`.
