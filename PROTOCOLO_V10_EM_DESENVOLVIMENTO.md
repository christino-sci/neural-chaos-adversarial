# Protocolo V10 — em desenvolvimento

> **Status:** proposta metodológica em desenvolvimento. Esta seção descreve o protocolo planejado para a V10; não afirma que a implementação esteja concluída nem que resultados tenham sido produzidos. Atualize esta documentação quando o notebook e as execuções forem verificados.

A V10 busca tornar a comparação de modelos mais justa, preservar todas as observações de validação e teste como alvos avaliáveis e manter o conjunto de teste isolado da seleção de hiperparâmetros.

## Protocolo planejado

### 1. Janelamento com contexto temporal anterior

As divisões cronológicas em treino, validação e teste são definidas primeiro. Ao construir janelas de validação e teste, o histórico imediatamente anterior ao início de cada bloco pode ser usado como **contexto de entrada**, sem incluir alvos de outro bloco. Assim, os primeiros instantes de validação e teste também geram previsões: o contexto pode vir do fim do bloco precedente, enquanto os alvos avaliados continuam pertencendo exclusivamente ao bloco correspondente.

- Treino: janelas e alvos pertencem ao bloco de treino.
- Validação: contexto histórico anterior é permitido; todos os alvos pertencem à validação.
- Teste: contexto histórico anterior é permitido; todos os alvos pertencem ao teste.
- O contexto não é contado como alvo, não altera os limites temporais dos splits e não pode incluir observações futuras em relação à previsão.

A implementação deve documentar os índices de cada bloco e verificar explicitamente a quantidade e a cobertura dos alvos para confirmar que não há descarte no início de validação/teste nem vazamento temporal.

### 2. HPO simétrico e congelamento dos parâmetros

Cada arquitetura incluída na busca recebe o mesmo orçamento de **30 trials** e utiliza o mesmo split e a mesma métrica de validação para seleção. Espaço de busca, limites, critério de parada, sementes e tratamento de trials inválidos devem ser registrados para tornar a comparação auditável.

Ao final da busca, salvar e congelar `best_params` por arquitetura, junto com o valor objetivo, o identificador do trial e a configuração completa. Depois do congelamento, não ajustar hiperparâmetros usando resultados do teste.

### 3. Teste uma única vez

O conjunto de teste fica reservado até que as buscas estejam concluídas e os parâmetros estejam congelados. Cada modelo final é treinado conforme o procedimento pré-definido, e o teste é avaliado **uma única vez por execução final**. Resultados de teste não devem motivar nova seleção de parâmetros, mudança de arquitetura ou escolha de checkpoint. Se houver alterações após a inspeção do teste, elas exigem uma nova avaliação claramente identificada como tal e um conjunto de teste ainda não consultado para uma afirmação confirmatória.

### 4. Avaliação adversarial

As avaliações FGSM/PGD planejadas para modelos diferenciáveis devem usar o modelo em modo de inferência (`model.eval()`), preservando o cálculo de gradientes necessário para obter as perturbações. Desativar cuDNN durante essa avaliação (`torch.backends.cudnn.enabled = False`) evita incompatibilidades de gradiente de algumas operações recorrentes. Restaurar o estado/configuração anterior ao terminar, inclusive em caso de erro.

Registrar modelo, split, ataque, norma, orçamento de perturbação, número de passos, tamanho do passo, sementes e estado do modo de inferência. A avaliação adversarial não deve atualizar pesos nem estatísticas de treinamento.

### 5. Métricas H×C separadas

Reportar cada componente separadamente, em vez de condensar os resultados em um único valor:

- **H:** entropia de permutação;
- **C:** complexidade estatística;
- **Distância H×C:** distância entre os pontos/curvas de referência e previsão no plano H×C, informando a definição utilizada.

Indicar claramente as séries comparadas (alvo, previsão limpa ou previsão adversarial), parâmetros ordinais (dimensão e atraso), normalização e intervalo usado. H, C e distância complementam, mas não substituem, as métricas de erro preditivo.

### 6. Baselines adicionais

Comparar as arquiteturas principais também com baselines simples, usando exatamente os mesmos alvos e splits:

- **Persistência:** previsão igual à última observação disponível.
- **Ridge autoregressivo:** regressão Ridge sobre lags da própria série, com janela e seleção de regularização definidas sem consultar o teste.
- **AR:** modelo autorregressivo; a ordem deve ser selecionada somente com dados de treino/validação e registrada.

Explicitar o contexto disponível a cada baseline e garantir que as previsões sejam alinhadas aos mesmos instantes dos demais modelos.

## Métricas preditivas adicionais

Além de MSE, RMSE e MAE, reportar:

- **R² (coeficiente de determinação):** indicar a escala e o conjunto usado; em séries curtas ou quase constantes, interpretar com cautela, pois pode ser negativo ou instável.
- **MAPE (erro percentual absoluto médio):** definir a convenção e documentar como valores-alvo nulos ou próximos de zero são tratados. MAPE pode ser indefinido ou exagerado nesses casos; não ocultar essa limitação nem substituir valores silenciosamente.

As métricas devem ser calculadas sobre os mesmos alvos, na mesma escala e com a mesma política de inversão de escala para todos os modelos. Se apresentadas na escala original, aplicar a transformação inversa antes do cálculo e registrar isso.

## Checklist de reprodutibilidade V10

- [ ] Splits cronológicos e índices de alvos documentados; nenhum alvo de validação/teste descartado.
- [ ] Contexto passado usado somente como entrada e sem vazamento de informação futura.
- [ ] Orçamento de 30 trials por arquitetura e busca feita apenas com treino/validação.
- [ ] `best_params` congelados e artefatos da busca salvos antes da avaliação de teste.
- [ ] Teste consultado uma única vez após o congelamento.
- [ ] Ataques executados com `model.eval()` e cuDNN desativado, sem atualização de pesos.
- [ ] H, C e distância H×C reportados separadamente, com definições e parâmetros.
- [ ] Persistência, Ridge autoregressivo e AR alinhados aos mesmos alvos.
- [ ] R² e MAPE reportados com escala, convenção e limitações documentadas.
- [ ] Versões de dependências, sementes, dispositivo, configurações e resultados brutos registrados.

> Até que a implementação e as execuções sejam verificadas, os itens acima devem ser tratados como **protocolo planejado da V10**, não como propriedades confirmadas dos notebooks existentes.
