<div align="center">

# Neural Chaos & Adversarial

### Aprendizado de máquina para previsão de dinâmica caótica — do benchmark sintético à série laser Santa Fe

[![Experimentos: Jupyter](https://img.shields.io/badge/experimentos-Jupyter%20Notebooks-orange?logo=jupyter)](https://jupyter.org/)
[![Framework: PyTorch](https://img.shields.io/badge/DL-PyTorch-ee4c2c?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Licença: MIT](https://img.shields.io/badge/licen%C3%A7a-MIT-blue.svg)](./LICENSE)

**Dois estudos complementares, duas perguntas distintas:**

| **01 · Sistemas sintéticos** | **02 · Série observada** |
|:---:|:---:|
| Lorenz · Rössler · mapa de Clifford | Santa Fe Time Series · Laser Series A |
| Comparação **ESN × LSTM × TCN** | Benchmark no conjunto **Santa Fe A** |
| Robustez adversarial de **LSTM/TCN** | Extensão para série temporal de referência |

</div>

> [!IMPORTANT]
> Este repositório contém **notebooks de experimentos**, não uma biblioteca Python empacotada nem um benchmark com resultados consolidados em uma tabela única. A descrição metodológica abaixo resume o protocolo implementado; conclusões numéricas devem ser extraídas de uma execução reproduzida dos notebooks. O estudo não valida telemetria orbital real nem estabelece desempenho de produção.

---

## Navegação

- [Em uma frase](#em-uma-frase)
- [Perguntas e recortes de publicação](#perguntas-e-recortes-de-publicação)
- [Experimento 1 — atratores sintéticos](#experimento-1--atratores-sintéticos)
- [Experimento 2 — Santa Fe Laser, Série A](#experimento-2--santa-fe-laser-série-a)
- [Protocolo de dados e modelos](#protocolo-de-dados-e-modelos)
- [Métricas: erro, estrutura e perturbação](#métricas-erro-estrutura-e-perturbação)
- [Reprodução](#reprodução)
- [Estrutura do repositório](#estrutura-do-repositório)
- [Escopo, limitações e leitura responsável](#escopo-limitações-e-leitura-responsável)
- [Licença](#licença)

## Em uma frase

O projeto estuda **previsão univariada de séries temporais caóticas**: primeiro compara um modelo de reservatório (ESN) com redes temporais profundas (LSTM e TCN) em sistemas sintéticos controlados; depois aplica o protocolo ao sinal laser **Santa Fe Series A**. No recorte adversarial, investiga como perturbações de entrada afetam as previsões de LSTM e TCN e se a mudança aparece tanto no erro quanto na estrutura ordinal da série prevista.

### Fluxo experimental

```mermaid
flowchart LR
    A[Dados] --> B[Ordenação temporal]
    B --> C[Split treino / validação / teste]
    C --> D[Escalonamento ajustado no treino]
    D --> E[Janelas univariadas: 50 observações]
    E --> F[ESN · LSTM · TCN]
    F --> G[Previsão de um passo]
    G --> H[MSE · RMSE · MAE]
    F --> I[Entradas perturbadas: FGSM / PGD]
    I --> J[Erro + divergência + estrutura H×C]
    H --> K[Figuras, tabelas e rastreamento]
    J --> K
```

> **Importante para interpretar:** os dois notebooks não constituem, por si sós, uma comparação direta entre os atratores sintéticos e Santa Fe. São regimes de dados distintos, com natureza, escala temporal e parâmetros de geração diferentes.

## Perguntas e recortes de publicação

Os notebooks organizam o estudo em dois recortes científicos e um conjunto transversal de artefatos de reprodutibilidade.

| Recorte | Pergunta central | Modelos / métodos | Evidência a analisar |
|---|---|---|---|
| **Paper ML — previsão limpa** | Como paradigmas de aprendizado temporal distintos se comparam ao prever uma observável de sistemas dinâmicos? | ESN, LSTM e TCN | MSE, RMSE, MAE, curvas de previsão, custo/complexidade e variação entre sementes, conforme disponível na execução. |
| **Paper DL — robustez adversarial** | Como as previsões de redes profundas se degradam quando a janela de entrada é perturbada? O erro acompanha mudanças na estrutura ordinal? | LSTM e TCN; FGSM e PGD | Métricas preditivas, divergência entre previsões, normas de perturbação e distância no plano entropia–complexidade. |
| **Anexo / reprodutibilidade** | Como preservar configuração, rastreabilidade e exportação dos artefatos? | Sementes, configuração, MLflow; Optuna no notebook Santa Fe | Parâmetros e metadados registrados, tabelas e figuras exportadas quando a execução os produz. |

### Hipóteses de trabalho registradas nos notebooks

1. O ranking entre arquiteturas pode depender do sistema dinâmico; não se deve pressupor um vencedor global.
2. Bom desempenho sem perturbações não implica automaticamente maior robustez relativa.
3. Medidas estruturais baseadas em entropia e complexidade podem revelar alterações que o erro pontual não resume completamente.
4. A ESN é um baseline não baseado em gradientes. Portanto, **não é comparada diretamente em ataques white-box FGSM/PGD** sem uma definição própria e apropriada de ataque.

Essas hipóteses orientam a análise; **não são resultados demonstrados** apenas por estarem listadas no notebook.

## Experimento 1 — atratores sintéticos

Notebook: [`Experimento_Atratores_ML_DL_.ipynb`](./Experimento_Atratores_ML_DL_.ipynb)

### Objetivo e recorte

Este experimento gera trajetórias de sistemas dinâmicos conhecidos e usa uma observável unidimensional — a **primeira coordenada** — para estudar previsão temporal. O notebook contempla:

| Sistema | Tipo | Como aparece no experimento |
|---|---|---|
| **Lorenz** | Sistema contínuo de equações diferenciais | Integração numérica com `odeint`; parâmetros padrão no código: σ = 10, β = 8/3, ρ = 28. |
| **Rössler** | Sistema contínuo de equações diferenciais | Integração numérica com `odeint`; parâmetros padrão no código: a = 0,2, b = 0,2, c = 5,7. |
| **Clifford** | Mapa iterativo discreto | 12.000 iterações no gerador; parâmetros a = −1,4, b = 1,6, c = 1,0, d = 0,7. |

Lorenz e Rössler são integrados sobre o intervalo de tempo configurado (padrão do notebook: `t_max = 80`, `dt = 0.01`). Clifford é um mapa discreto: suas iterações **não compartilham a mesma unidade de tempo físico** dos sistemas contínuos.

### Recorte ML: comparação em condição limpa

A comparação principal considera três famílias temporais:

- **ESN (Echo State Network):** reservatório recorrente fixo e readout Ridge treinado. A configuração inclui reservatório de 300 unidades, raio espectral 0,9, esparsidade 0,10 e regularização Ridge α = 1,0.
- **LSTM:** rede recorrente com estado de memória; configuração de referência com 64 unidades ocultas e dropout 0,2.
- **TCN (Temporal Convolutional Network):** convoluções temporais causais/dilatadas, blocos residuais e canais `(16, 32, 64)`; kernel 3 e dropout 0,2.

A comparação deve ser feita **por sistema dinâmico**, além de qualquer resumo agregado. A ESN funciona como baseline de reservatório; LSTM e TCN são modelos treinados por gradiente.

### Recorte DL: sensibilidade adversarial

Para LSTM e TCN, o notebook define avaliação com ataques **FGSM** (um passo pelo gradiente) e **PGD** (atualizações iterativas projetadas), aplicados às janelas de entrada. A grade de magnitudes ε configurada é:

`0, 0.0025, 0.005, 0.0075, 0.010, 0.020, 0.050, 0.100`

A configuração PGD indica 10 passos e tamanho de passo proporcional a ε (`pgd_alpha_ratio = 0.25`). As perturbações atuam sobre a **entrada do modelo** no contexto do benchmark; não representam automaticamente ruído físico de sensor ou uma ameaça operacional real.

### Preparação e tamanho dos conjuntos

- Split cronológico: **70% treino / 15% validação / 15% teste**.
- O `StandardScaler` é ajustado no treino; validação e teste recebem a transformação já ajustada.
- A janela de entrada tem **50 passos** e o horizonte é **1 passo à frente**.
- O dado usado pelo preditor é univariado (primeira coordenada), não uma reconstrução multivariada completa do estado do sistema.

Com a configuração de referência e os dados apresentados no notebook, os tamanhos resultantes são:

| Sistema | Janelas de treino | Janelas de validação | Janelas de teste |
|---|---:|---:|---:|
| Lorenz | 5.550 | 1.150 | 1.150 |
| Rössler | 5.550 | 1.150 | 1.150 |
| Clifford | 8.350 | 1.750 | 1.750 |

O tamanho da amostra não é idêntico entre os três sistemas: Clifford usa outra quantidade de iterações. Considere isso ao comparar resultados agregados.

## Experimento 2 — Santa Fe Laser, Série A

Notebook: [`Experimento_V9_ML_DL_Santa_Fe_Serie_A.ipynb`](./Experimento_V9_ML_DL_Santa_Fe_Serie_A.ipynb)

### Objetivo e diferença em relação ao experimento sintético

Este notebook obtém uma série unidimensional pela chamada `reservoirpy.datasets.santafe_laser()` e a adapta ao mesmo formato geral de janelas temporais. Assim, ele desloca a análise de trajetórias geradas por equações/mapa para um **sinal laser de referência**.

> **Nota de versão:** o cabeçalho do notebook V9 contém texto herdado que menciona Lorenz, Rössler e Clifford. Entretanto, a célula de carregamento constrói `DATA` a partir de `santafe_laser_data`. Para entender a execução V9, prevalecem o fluxo de dados e as células efetivamente executadas, não esse texto de cabeçalho desatualizado.

### Recortes ML e DL

A intenção declarada no notebook é manter a mesma separação:

- **ML:** comparar ESN, LSTM e TCN para previsão univariada;
- **DL:** avaliar a sensibilidade de LSTM e TCN a FGSM/PGD, relacionando degradação preditiva e estrutural;
- **Anexo:** rastrear configurações e experimentos, e exportar tabelas/figuras.

A série é organizada com janela 50, horizonte 1 e split temporal 70/15/15. A saída registrada no notebook contém 7.015 janelas de treino, 1.463 de validação e 1.465 de teste. A visualização animada apresentada cobre os primeiros 1.000 pontos, por conveniência de exibição; isso não significa que o treinamento use apenas esses pontos.

### Otimização e rastreamento

O notebook V9 importa **Optuna**, configura armazenamento SQLite (`outputs_v5/optuna_study.db`) e inclui opções de rastreamento com **MLflow**. A presença dessas ferramentas não deve ser interpretada como prova de que toda busca ou registro foi executado com sucesso: confirme as células executadas, estudos persistidos e arquivos gerados na sua execução.

## Protocolo de dados e modelos

### Janelamento supervisionado

Em termos conceituais, cada exemplo utiliza uma janela passada de comprimento `window_size` para estimar um valor futuro separado por `horizon`:

```text
entrada:  [x(t-49), ..., x(t)]  →  alvo: x(t + horizonte)
```

Na configuração-base, `window_size = 50` e `horizon = 1`. É uma tarefa de **previsão direta de um passo**, não uma previsão recursiva de horizonte longo, a menos que uma célula específica do notebook faça essa extensão.

### Divisão temporal e prevenção de vazamento

O protocolo divide a série em blocos cronológicos e só então constrói as janelas de cada bloco. O scaler é ajustado exclusivamente no trecho de treino. Essa decisão evita usar estatísticas futuras para normalizar o treino. Ao alterar a preparação, preserve a ordem temporal e confira se janelas nos limites entre splits não incorporam indevidamente informação do futuro.

### Configuração de referência

| Parâmetro | Configuração registrada |
|---|---:|
| Semente-base | 42 |
| Repetições | 10 |
| Split | 70% / 15% / 15% |
| Janela / horizonte | 50 / 1 |
| Batch size | 64 |
| Épocas máximas | 20 |
| Early stopping patience | 5 |
| Learning rate | 0,001 |
| LSTM: hidden size | 64 |
| TCN: canais / kernel | (16, 32, 64) / 3 |
| ESN: reservatório / raio espectral | 300 / 0,9 |
| Parâmetros ordinal H×C | dimensão 3 / atraso 1 |

Os valores estão definidos como configuração de referência nos notebooks e podem ser modificados. Para citar ou comparar uma execução, registre os valores **realmente utilizados**, não apenas os defaults.

### Por que normalização espectral aparece

O código usa `spectral_norm` em algumas camadas lineares/convolucionais de LSTM e TCN. Isso é parte da parametrização das camadas, mas **não demonstra por si só um limite global de Lipschitz para toda a arquitetura**, nem é evidência suficiente de robustez adversarial.

## Métricas: erro, estrutura e perturbação

### Erro preditivo

- **MSE:** média dos erros ao quadrado; penaliza mais fortemente erros grandes.
- **RMSE:** raiz do MSE, na escala da variável avaliada.
- **MAE:** média dos erros absolutos, menos sensível a grandes desvios isolados que o MSE.

Compare essas métricas sobre o mesmo split e na mesma escala. Se os valores forem calculados em dados padronizados, deixe isso explícito; não os apresente como erro na unidade original sem inversão da transformação.

### Estrutura ordinal — plano H×C

O notebook calcula **entropia de permutação** `H` e **complexidade estatística** `C` usando padrões ordinais (com dimensão 3 e atraso 1 na configuração de referência). A distância euclidiana entre dois pares `(H, C)` é usada para quantificar a mudança entre séries, incluindo a verdade e as previsões limpa/adversarial, conforme o fluxo do experimento.

Essa análise complementa o erro numérico: duas previsões podem ter erro semelhante e estrutura ordinal diferente. H×C não substitui métricas preditivas, e seu resultado depende da duração da série e dos parâmetros ordinais escolhidos.

### Divergência entre previsões e tamanho da perturbação

O notebook define **Adversarial Prediction Divergence (APD)** como a média de `log(|y_adv − y_clean| + ε₀)`, com `ε₀` pequeno para estabilidade numérica. Também registra normas médias L2 e L∞ da diferença entre janela perturbada e original.

> **APD não é expoente de Lyapunov.** O notebook distingue a divergência entre duas previsões sob perturbação de uma estimativa de sensibilidade exponencial de trajetórias. Não interprete APD como medida física de caos.

## Reprodução

Os experimentos são notebooks e devem ser executados em ambiente Jupyter ou Google Colab com acesso à instalação de pacotes. Como este repositório **não contém `requirements.txt` nem ambiente travado**, a instalação descrita aqui é indicativa; consulte as células de instalação e as versões necessárias no notebook escolhido.

### 1. Obtenha o projeto

```bash
git clone https://github.com/christino-sci/neural-chaos-adversarial.git
cd neural-chaos-adversarial
```

### 2. Abra o notebook

Com Jupyter instalado:

```bash
jupyter notebook
```

Abra um dos notebooks na interface e execute as células em ordem. No notebook Santa Fe, as células usam `%pip` para instalar `reservoirpy` e `optuna`; em um ambiente já preparado, confirme os pacotes antes de executar. Em um notebook local, os comandos mágicos `%pip` funcionam em kernels Jupyter; fora dele, instale os pacotes pelo terminal.

### 3. Preserve a rastreabilidade

Antes de uma execução comparável ou destinada a publicação:

1. registre commit, versão de Python, versões de pacotes e dispositivo usado;
2. fixe e documente sementes e parâmetros;
3. execute todos os modelos sobre os mesmos splits;
4. mantenha teste separado de seleção de hiperparâmetros;
5. salve os resultados brutos, não somente imagens ou médias;
6. reporte média e dispersão entre repetições, quando aplicável;
7. registre falhas, células não executadas e alterações feitas ao notebook.

Os notebooks criam/configuram a pasta `outputs_v5` para artefatos; os arquivos efetivamente produzidos dependem das células executadas.

## Estrutura do repositório

```text
.
├── README.md
├── LICENSE
├── Experimento_Atratores_ML_DL_.ipynb
└── Experimento_V9_ML_DL_Santa_Fe_Serie_A.ipynb
```

| Arquivo | Função |
|---|---|
| `Experimento_Atratores_ML_DL_.ipynb` | Benchmark sintético com Lorenz, Rössler e mapa de Clifford; comparação ML e análise adversarial DL. |
| `Experimento_V9_ML_DL_Santa_Fe_Serie_A.ipynb` | Pipeline de previsão com Santa Fe Laser Series A, incluindo preparação temporal, modelos, análise adversarial e opções de rastreamento. |
| `LICENSE` | Termos da licença MIT. |

## Escopo, limitações e leitura responsável

- **Previsão de um passo:** os defaults descrevem previsão univariada com janela 50 e horizonte 1; não equivalem automaticamente a previsão de longo prazo.
- **Observável parcial:** no benchmark sintético, o modelo recebe a primeira coordenada, não o estado completo do atrator.
- **Dois tipos de dado:** dados sintéticos controlados e Santa Fe Laser são tarefas distintas; não agregue seus resultados sem justificar a comparabilidade.
- **Ataques restritos ao protocolo:** FGSM/PGD são perturbações white-box para avaliação experimental de modelos diferenciáveis. Não são, por si sós, um estudo de segurança abrangente.
- **ESN e ataques de gradiente:** a ESN não entra na comparação FGSM/PGD direta indicada pelo protocolo; ataques a modelos não diferenciáveis exigiriam outra metodologia.
- **Resultados não são conclusões:** figuras ou saídas embutidas em um notebook não substituem a repetição do experimento e a análise da variabilidade.
- **Sem validação operacional:** os resultados não demonstram validade para telemetria orbital, sistemas físicos em produção ou qualquer domínio não avaliado diretamente.
- **Reprodutibilidade em evolução:** versões de dependências não estão fixadas em um manifesto; ambientes diferentes podem gerar resultados ou comportamentos diferentes.

## Citação e crédito

Ao reutilizar o código, os dados ou os resultados, cite este repositório e descreva a versão/commit dos notebooks executados. Para citações acadêmicas, inclua também a referência original do conjunto Santa Fe e a fonte apropriada dos sistemas dinâmicos utilizados.

## Licença

Distribuído sob a licença **MIT**. Consulte [`LICENSE`](./LICENSE) para o texto integral.

---

<div align="center">

**Sistemas dinâmicos · séries temporais · ML · DL · robustez adversarial**

</div>
