# Previsões climáticas subsazonais

Pipeline para gerar previsões subsazonais individuais e multimodelo a partir dos
modelos SubC e do CPTEC-BAM1.2. O fluxo operacional produz previsões sem
calibração e calibradas por regressão linear e Cox, escreve os produtos em
NetCDF e gera mapas para as regiões operacionais.

## Estado atual

Os runners operacionais seguem a separação usada no projeto `seasonal`:

- `src/run/operational.py`: coordena realtime e verificação;
- `src/run/operational_realtime.py`: entrypoint do realtime;
- `src/run/realtime.py`: núcleo do processamento realtime;
- `src/run/operational_verification.py`: entrypoint da verificação;
- `src/run/verification.py`: núcleo da validação cruzada e das métricas.

O fluxo contempla:

- seleção da última quarta-feira disponível a partir de uma data de referência;
- download dos forecasts CFSv2, ESRL/FIM e GEFSv12 via IRI Data Library;
- uso do forecast BAM1.2 disponível na árvore local;
- detecção dos modelos realmente disponíveis antes do processamento;
- produtos para modelos individuais e multimodelo;
- variáveis `prec` e `t2mt`;
- calibrações `nocalib`, `regr` e `cox`;
- paralelização da calibração Cox e da geração de mapas;
- escrita atômica dos NetCDFs por meio de arquivos temporários `.part`;
- geração e atualização seletiva dos mapas;
- aplicação Streamlit para consultar as figuras geradas.

O pipeline moderno de verificação calcula e escreve os campos em validação
cruzada e gera mapas, diagramas de confiabilidade e curvas ROC para os oito
períodos configurados. Os mapas reutilizam o renderizador, as regiões e as
paletas do `seasonal`; os diagramas preservam seu desenho e suas convenções de
bins. Implementações anteriores permanecem em `legacy/` apenas como referência.

As figuras de verificação são salvas em
`figures/subc/v1/verification/<calibration>/<model>/<YYYYMMDD00>/`, separando
inicializações diferentes do mesmo mês. Os títulos indicam o mês de emissão,
o período em dias e a climatologia configurada (atualmente 1999–2016).
O viés de precipitação usa a escala mensal do `seasonal` para todos os períodos
de 7 a 30 dias, com os mesmos limites e cores; nenhuma métrica é transformada.

Para gerar somente gráficos de NetCDFs operacionais existentes:

```bash
python -m subseasonal.src.run.operational_verification \
    --forecast-date 20261014 --model cfs --var prec --calibration regr \
    --skip-verification
```

Para gerar um caso real isolado de validação (112 NetCDFs, 64 mapas e 48
diagramas para uma região), sem alterar as saídas operacionais:

```bash
python -m subseasonal.scripts.validate_verification_graphics
```

O caso padrão usa CFS, precipitação, regressão e inicialização de 14/10/2026,
com mapas da região amazônica. Para limitar a memória, o script cria cópias
regionais das entradas reais, preservando todos os anos, membros e dias,
e chama as funções de cálculo existentes sem modificá-las. Os arquivos
originais permanecem intactos. As saídas ficam em
`subseasonal/validation/verification_case/`. Use `--skip-products` para repetir
somente a geração gráfica. `--crop-region as --regions as am` usa entradas
da América do Sul e gera figuras das duas regiões; `--full-domain` usa as
entradas globais e exige mais memória.
O script também aceita `--model multimodel`, `--var t2mt`, `--calibration`,
`--forecast-date` e `--output-root`. Execute os comandos a partir da raiz que
contém `seasonal` e `subseasonal`.

## Modelos

| Identificador | Modelo | Origem do forecast | Diretório |
|---|---|---|---|
| `cfs` | NCEP CFSv2 | download IRI | `cfs` |
| `esrl` | ESRL FIM | download IRI | `esrl` |
| `gefs` | EMC GEFSv12 | download IRI | `gefs` |
| `bam` | CPTEC BAM1.2 | base local | `bam12` |
| `multimodel` | SubC + BAM1.2 | modelos disponíveis | `multimodel` |

O multimodelo atribui peso igual a cada modelo, e não a cada membro. São
necessários pelo menos dois modelos disponíveis para construí-lo.

## Variáveis e observações

- `prec`: precipitação acumulada, calibrada com observações GPCP;
- `t2mt`: temperatura a 2 metros média, calibrada com observações ERA5 e
  convertida de kelvin para graus Celsius.

Para precipitação, hindcast e forecast são selecionados na grade espacial exata
das observações antes das calibrações.

## Períodos

Os períodos são configurados em `src/config/parameters_run.yaml`. Os limites
finais são exclusivos durante o cálculo:

| Período | Leads | Duração |
|---|---:|---:|
| `week01` | 0–6 | 7 dias |
| `week02` | 7–13 | 7 dias |
| `week03` | 14–20 | 7 dias |
| `week04` | 21–27 | 7 dias |
| `fort01` | 0–13 | 14 dias |
| `fort02` | 14–27 | 14 dias |
| `3wks01` | 0–20 | 21 dias |
| `mnth01` | 0–29 | 30 dias |

Precipitação é acumulada e temperatura é calculada pela média em cada período.

A climatologia usa 1999–2016. Para cada ano são consideradas três
inicializações semanais, formando 54 amostras. As estatísticas de hindcast usam
exclusão leave-one-year-out quando aplicável.

## Execução operacional

Um guia com exemplos completos está disponível em [`RUNNERS.md`](RUNNERS.md).

Execute a partir da raiz que contém os pacotes `seasonal` e `subseasonal`:

```bash
cd /scripts/clima/denis

/scripts/subsaz/miniconda3/envs/subc/bin/python \
    -m subseasonal.src.run.operational \
    --forecast-date 20260831 \
    --include-multimodel
```

`--forecast-date` é uma data de referência no formato `YYYYMMDD`. O runner
seleciona a quarta-feira mais recente, incluindo a própria data quando ela já é
quarta-feira. Por exemplo, `20260831` é resolvida para `20260826`.

Por padrão, o comando acima processa as duas variáveis, os modelos individuais
disponíveis, o multimodelo solicitado, as três calibrações e os mapas.

### Opções principais

```text
--var all|prec|t2mt
--model all|multimodel|cfs|esrl|gefs|bam
--calibration all|nocalib|regr|cox
--include-multimodel
--skip-download
--overwrite-download
--cox-workers N
--skip-maps
--only-maps
--map-workers N
--overwrite-maps
```

### Exemplos

Processar apenas precipitação do multimodelo, usando arquivos já baixados:

```bash
/scripts/subsaz/miniconda3/envs/subc/bin/python \
    -m subseasonal.src.run.operational_realtime \
    --forecast-date 20260826 \
    --var prec \
    --model multimodel \
    --skip-download
```

Processar apenas regressão para o CFS e não gerar mapas:

```bash
/scripts/subsaz/miniconda3/envs/subc/bin/python \
    -m subseasonal.src.run.operational_realtime \
    --forecast-date 20260826 \
    --var prec \
    --model cfs \
    --calibration regr \
    --skip-maps
```

Regenerar somente mapas a partir dos NetCDFs existentes:

```bash
/scripts/subsaz/miniconda3/envs/subc/bin/python \
    -m subseasonal.src.run.operational_realtime \
    --forecast-date 20260826 \
    --model multimodel \
    --only-maps \
    --overwrite-maps \
    --map-workers 2
```

O BAM é preparado automaticamente a partir de `/dados/subsaz/funceme/YYYYMMDD00/`,
usando a mesma emissão de quarta-feira selecionada para os outros modelos.
Os arquivos `pr_daily_cptec_fcst_YYYYMMDD.nc` e `tp_daily_cptec_fcst_YYYYMMDD.nc`
são validados e copiados para `forecast/bam12/AAAA/AAAAMM/`, preservando a origem.
Destinos existentes válidos são reutilizados. Esse preparo local também ocorre
com `--skip-download`, mas não no modo `--only-maps`. Nenhuma outra emissão é
usada como substituta. Origens ausentes são registradas no log; um BAM solicitado
explicitamente causa erro se o arquivo não estiver presente. Arquivos inválidos
interrompem o preparo sem publicar uma cópia parcial.

### Verificação mensal

O runner aceita `--month 1..12` para verificar o mês inteiro. Para cada ano
climatológico (1999–2016), usa as quatro primeiras quartas-feiras do mês
(dias 1–7, 8–14, 15–21 e 22–28); descarta a quinta, quando existir.
Cada posição é calibrada com sua janela anterior/central/seguinte, retirando
as três inicializações do ano avaliado: 51 amostras de treinamento por fold.
As quatro posições dos 18 anos são reunidas em 72 amostras antes de calcular
as métricas e os diagramas. `week01` etc. continuam identificando os períodos
de previsão, e não as quatro posições de inicialização.

As janelas mensais reutilizam a mesma construção do realtime. Na primeira
posição de janeiro, todos os anos usam a primeira, a segunda e a terceira
inicializações de janeiro, mantendo a primeira como alvo. Na quarta posição
de dezembro, usam a terceira e a quarta de dezembro e a primeira de janeiro
do ano seguinte; o grupo de 2016 inclui janeiro de 2017. A quarta de dezembro
continua como alvo. O ano usado na exclusão identifica o grupo do alvo, que
contém três inicializações, inclusive a vizinha de janeiro do ano seguinte.

A partir de `/scripts/clima/denis`, para outubro:

```bash
MONTH=10 MODEL=cfs VAR=prec CALIBRATION=regr \
    bash subseasonal/scripts/run_verification_monthly.sh
```

Sem `MODEL`, `VAR` e `CALIBRATION`, o script seleciona o multimodelo,
todos os modelos individuais, ambas as variáveis e todas as calibrações.
Use `--no-include-multimodel` para processar apenas os modelos individuais.
Os participantes do multimodelo são fixos nas quatro posições e precisam
ter todas as entradas necessárias.
`WORKERS` controla os processos (padrão 2) e `PYTHON_BIN` seleciona o Python.
Os logs do script ficam em `/dados/mmclima/multimodelo/subseasonal/logs/`.

O script chama `subseasonal.src.run.operational_verification --month 10`.
As opções existentes continuam disponíveis: `--skip-verification` gera mapas
e diagramas dos NetCDFs existentes; `--only-maps` e `--only-diagrams` limitam
os gráficos. A sobrescrita exige `--overwrite-verification`,
`--overwrite-maps` ou `--overwrite-diagrams`, conforme a etapa.

Os NetCDFs mensais ficam no diretório de cada modelo e terminam em
`_AAAAMM0100.nc`. Por exemplo, janeiro gerado em 2026 termina
em `_2026010100.nc`. O ano padrão é o da geração em Brasília. Use
`--year` com `--month` para indicar outro ano, inclusive ao ler os NetCDFs
para gerar figuras. O ano identifica o produto e não muda as amostras
históricas usadas na verificação. As figuras continuam no subdiretório
`monthNN` da árvore de verificação.

Por mês e variável, o runner faz REGR e depois COX para o multimodelo e
repete essa ordem para cada modelo individual. Quando a seleção permite
reuso, guarda as observações e as médias agregadas em
`intermd_inputs_<variável>_monthNN`. O multimodelo usa as mesmas médias
dos modelos individuais com peso igual por modelo. O runner apaga as médias
após o último uso e as observações após terminar a fila calibrada. O
`nocalib` roda depois e continua usando os membros individuais.
Use `CALIBRATION=calibrated` no script para rodar somente REGR e COX.

No `nocalib` mensal, o runner lê e processa faixas de até 20 latitudes
sequencialmente. Cada faixa conserva todos os membros e amostras requeridos
pelos limiares. Após uma interrupção, as faixas já validadas são reaproveitadas.
Ao completar uma janela, o runner junta as faixas no checkpoint da janela
e remove os arquivos temporários das faixas.

Na retomada, conjuntos mensais completos são reabertos e reaproveitados.
Se a escrita tiver parado no meio, os quatro checkpoints válidos permitem
refazer só os produtos finais. Use `--overwrite-verification` para
substituir produtos completos ou parciais sem checkpoints válidos.

Na verificação mensal, cada inicialização é agregada antes de carregar a
seguinte, e os folds são preparados um por vez. As fórmulas de calibração e
as amostras permanecem as mesmas. No Cox, cada janela tem seu próprio pool
de workers, iniciado com `spawn` e encerrado antes da janela seguinte.

Uma janela concluída é salva com compressão sem perda em, por exemplo:

```text
/dados/mmclima/multimodelo/subseasonal/posproc/subc/v1/verification/cox/bam12/intermd_prec_month11/week01.nc
```

Os checkpoints contêm somente os cinco produtos de previsão e as cinco
referências observacionais necessárias à verificação. Ao repetir o mesmo
comando, janelas válidas são reutilizadas. A validação considera código,
configuração, participantes, datas e tamanho/data de modificação dos arquivos
de entrada; não calcula o hash do conteúdo dos NetCDFs de entrada. Mudanças
nesses identificadores exigem recalcular a janela. Uma janela interrompida
antes de completar seu checkpoint precisa ser refeita.

Após as quatro janelas, as mesmas 72 amostras são reunidas antes de calcular
as métricas mensais. Os checkpoints e a pasta `intermd_prec_month11` são
removidos somente depois de gerar e reabrir os 112 NetCDFs finais. Em caso de
falha na finalização, permanecem disponíveis para retomada. Quando existirem
arquivos finais parciais, use `--overwrite-verification` para substituí-los.
O log informa o ano/fold em processamento. O realtime e a verificação semanal
mantêm o fluxo anterior.

O realtime e a verificação usam o mesmo componente de ajuste Cox em
`src/calibration/cox_fitter.py`. Ele simplifica a montagem da covariável única
`hindcast_anomaly` e calcula diretamente o quantil central usado internamente
pelo lifelines, evitando estatísticas descritivas que não são utilizadas.
O solver, normalização, tratamento de empates, tolerâncias, curvas de
sobrevivência, erros padrão e intervalos de confiança continuam sendo os
originais da biblioteca. A composição das amostras e o tratamento de falhas
em `cox.py` permanecem iguais.

A otimização foi validada para lifelines 0.30.0. Uma checagem da versão e do
código das interfaces internas ativa automaticamente o fitter original quando
essas interfaces mudam. A biblioteca instalada não é modificada, e não há
patches globais durante os cálculos operacionais. Esquemas de ajuste diferentes
do caso esperado usam o pré-processamento original.

O diagnóstico `subseasonal.scripts.validate_shared_cox` compara as saídas
originais e otimizadas em uma amostra de dados reais BAM/GPCP, tanto para um
fold com 51 amostras quanto para o forecast de 04/11/2026 com 54 amostras.
Recebe `--output` para indicar o relatório em `/dados` e `--repeats` para a
quantidade de repetições. O diagnóstico de investigação interna continua
utilizando explicitamente o fitter original como referência.

Existe também um motor **experimental**, `src/calibration/cox_vectorized.py`,
para o caso usado pelo sistema: uma covariável, pesos unitários e todas as
amostras marcadas como eventos observados. Ele calcula gradiente, Hessiana e
log-verossimilhança de Efron em blocos de pontos independentes, com passo e
convergência individuais. A curva basal continua usando Breslow, como no
lifelines. O ajuste de cada ponto usa os pares finitos de observação e
hindcast e exige pelo menos três pares. O motor vetorizado agrupa os pontos
com as mesmas datas válidas. Pontos com baixa variância, problemas
numéricos ou convergência duvidosa são encaminhados ao ajuste original,
que usa a mesma regra de pares válidos.

O motor padrão é `vectorized`, tanto no realtime quanto na verificação,
com blocos de 256 pontos e fallback por ponto para o ajuste original.
Para selecionar explicitamente o motor anterior nos dois fluxos:

```bash
SUBSEASONAL_COX_BACKEND=legacy <comando-do-pipeline>
```

Também é possível passar `backend="vectorized", block_size=256` diretamente
para `get_cox_results`. Os workers recebem somente seu bloco e há limite de
tarefas pendentes. A seleção do motor e do tamanho do bloco entra na assinatura
dos checkpoints mensais, evitando reutilização entre configurações distintas.
As fórmulas de interpolação e os escritores NetCDF são compartilhados, sem
mudança de nomes, coordenadas ou dimensões dos produtos.

A ordem das operações de ponto flutuante muda; o modo experimental não promete
igualdade bit a bit. Sua validação deve comparar valores, máscaras de NaN,
curvas, métricas e eventos limítrofes. As tolerâncias `rtol=1e-8, atol=1e-9`
usadas nos diagnósticos são critérios de teste, não uma homologação científica
para qualquer grade, mês ou modelo. Ao aplicar a novos modelos ou meses, validar uma janela representativa.

Para comparar os motores com dados reais sem gerar produtos operacionais:

```bash
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /scripts/subsaz/miniconda3/envs/subc/bin/python \
    -m subseasonal.scripts.validate_vectorized_cox \
    --output /dados/mmclima/multimodelo/subseasonal/posproc/subc/v1/verification/cox/bam12/vectorized_cox_prototype_validation_prec_month11.json
```

Esse diagnóstico usa 60 pontos, um fold de 51 amostras e o forecast real BAM de
04/11/2026 com 54 amostras, incluindo os oito períodos. Informa tempo, retornos
ao motor original e diferenças por produto. Uma janela completa e as métricas
mensais ainda precisam de qualificação específica em dados reais.

Para medir os custos do Cox sem executar uma janela global completa:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    /scripts/subsaz/miniconda3/envs/subc/bin/python \
    -m subseasonal.scripts.profile_cox_verification \
    --model bam --month 11 --workers 5 \
    --output /dados/mmclima/multimodelo/subseasonal/posproc/subc/v1/verification/cox/bam12/profile_cox_prec_month11.json
```

O diagnóstico usa 60 pontos distribuídos pelo globo, os oito períodos e o
primeiro fold da primeira janela, preservando as 51 amostras de treinamento.
Compara resultados sequenciais e paralelos e mede preparação, ajustes e
transferência de dados. O teste de transferência da grade completa usa valores
repetidos apenas para reproduzir o tamanho do bloco; não gera previsões com
eles. Os tempos incluem o custo do profiler e não devem ser extrapolados
diretamente para o tempo operacional global. Somente o relatório JSON é
persistido; os arquivos temporários do profiler ficam em `/tmp`.

Para validar um caso real regional sem escrever na árvore operacional:

```bash
/scripts/subsaz/miniconda3/envs/subc/bin/python \
    -m subseasonal.scripts.validate_verification_graphics \
    --month 10 --model cfs --var prec --calibration regr \
    --output-root subseasonal/validation/verification_month10
```

### Verificação

A verificação é opt-in no runner geral:

```bash
/scripts/subsaz/miniconda3/envs/subc/bin/python \
    -m subseasonal.src.run.operational \
    --forecast-date 20260826 \
    --run-verification \
    --skip-verification-maps \
    --skip-verification-diagrams
```

Também pode ser executada separadamente:

```bash
/scripts/subsaz/miniconda3/envs/subc/bin/python \
    -m subseasonal.src.run.operational_verification \
    --forecast-date 20260826 \
    --model multimodel \
    --cox-workers 4 \
    --skip-maps \
    --skip-diagrams
```

Para cada ano de 1999–2016, as três inicializações climatológicas do ano são
retiradas do treinamento e somente a inicialização central é usada como alvo.
Cada fold possui 51 amostras de treinamento, e as métricas finais usam 18 alvos
independentes. Cada combinação de variável, modelo e calibração escreve 112
NetCDFs: oito métricas e seis campos de diagramas para cada um dos oito períodos.

## Diretórios de dados e produtos

Os caminhos são centralizados em `src/config/paths.py`, sob:

```text
/dados/mmclima/multimodelo/subseasonal/
├── hindcast/
├── forecast/
├── obs/
├── posproc/
├── figures/
└── logs/
```

Os produtos de uma inicialização seguem, em linhas gerais:

```text
posproc/subc/v1/forecast/<calibracao>/<modelo>/<ano>/<YYYYMMDD00>/
figures/subc/v1/forecast/<calibracao>/<modelo>/<ano>/<YYYYMMDD00>/
```

Os NetCDFs incluem metadados de inicialização, início e fim da validade,
variável, modelo, calibração, período e instituição.

## Configuração

- `src/config/models.yaml`: modelos, versões, diretórios, dimensões e conversões;
- `src/config/variables.yaml`: nomes internos e agregação das variáveis;
- `src/config/observations.yaml`: GPCP e ERA5;
- `src/config/parameters_run.yaml`: climatologia, calibrações e períodos;
- `src/config/paths.py`: raízes de entrada, saída, figuras e logs.

## Testes

O ambiente operacional não possui `pytest`, mas toda a suíte usa `unittest` e
pode ser executada da raiz do repositório:

```bash
cd /scripts/clima/denis

/scripts/subsaz/miniconda3/envs/subc/bin/python \
    -m unittest discover -s subseasonal/tests -v
```

Na última validação, os 161 testes passaram. A suíte cobre configuração,
normalização de coordenadas e dimensões, downloads, forecast, hindcast,
observações, períodos, calibrações, multimodelo, escrita dos produtos, runner,
mapas e aplicação Streamlit.

Testes Cox com amostras sintéticas podem emitir avisos de convergência do
`lifelines`; esses avisos não representam, por si só, falha da suíte.

## Estrutura do código moderno

```text
src/
├── calibration/   # nocalib, regressão, Cox e estatísticas
├── config/        # configuração e caminhos
├── data/          # downloads SubC e ERA5
├── forecast/      # leitura e agregação dos forecasts
├── hindcast/      # leitura, multimodelo e estatísticas históricas
├── io/            # nomes, metadados e escrita NetCDF
├── observation/   # leitura e estatísticas GPCP/ERA5
├── plotting/      # mapas operacionais de forecast
├── processing/    # períodos, climatologia e produtos realtime
└── run/           # núcleos e entrypoints operacionais
```

O conteúdo de `legacy/` e `old-scripts/` não faz parte do fluxo moderno.

## Logs

O logging é independente e fica em `src/config/simple_logging.py`, com um
helper local em `scripts/log_capture.sh`. Não usa cron, serviço externo,
compactação ou arquivos JSON de controle.

Os logs novos ficam em `/dados/mmclima/multimodelo/subseasonal/logs/realtime.log`.
Cada arquivo tem rotação a 20 MB e cinco cópias antigas, limitando essa família
a aproximadamente 120 MB. O monitoramento, quando solicitado, é gravado no mesmo arquivo. Uma pequena trava vazia protege a
rotação contra escritas simultâneas de workers.

O primeiro exemplo de um WARNING é mantido; repetições são contadas e
resumidas a cada mil ocorrências e no encerramento normal. Erros e tracebacks
não são suprimidos. Os lançadores gravam uma única vez e preservam a saída
ao vivo. Não há prazo por idade nem retenção diferenciada para falhas.

Relatórios científicos e resultados de validação continuam separados em
`posproc`, fora da rotação. Logs históricos e arquivos já abertos por
execuções anteriores são preservados; essas execuções não são reiniciadas.
