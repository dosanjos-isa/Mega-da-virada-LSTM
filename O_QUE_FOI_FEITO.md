# O que foi feito no projeto Mega da Virada

**Período:** 04/11/2026 a 25/12/2026. Horários de Manaus.
**Fontes:** histórico do Git, logs de treino, datas dos arquivos e decisões registradas.

## 1. Resumo em 1 minuto

- O objetivo era usar o histórico da Mega-Sena, com peso maior para a Mega da Virada, e gerar 10 jogos para a Virada de 2026.
- **Está feito.** Os jogos foram gerados e congelados em 25/12/2026, às 21h39.
- Quem gerou foi o **M1-V**, um modelo estatístico simples. **Não foi a LSTM.**
- A placa de vídeo RTX 4050 foi usada nos treinos.
- **Não há sinal de que o modelo preveja sorteios.** Os jogos têm a mesma chance de quaisquer outros.

## 2. Os 10 jogos

| Jogo | Dezenas |
|---|---|
| 1 | 05 27 41 47 52 59 |
| 2 | 08 22 27 46 48 56 |
| 3 | 04 13 27 34 39 50 |
| 4 | 21 37 45 50 53 59 |
| 5 | 03 10 12 29 42 47 |
| 6 | 11 19 23 29 45 58 |
| 7 | 08 14 27 30 41 51 |
| 8 | 16 19 23 42 48 51 |
| 9 | 01 09 13 40 41 48 |
| 10 | 07 08 27 34 42 47 |

Arquivos em `artifacts/prospectivo_2026`. Registro no commit `d083fe0`.
SHA-256 dos jogos: `06293c1707fd2fbba9f52e1b480dd5a025c6cab22cbca8c816220df12f144282`
Esse código é a impressão digital do arquivo: se alguém mudar um número, ele muda.

## 3. Que modelo é esse

O M1-V dá um peso para cada uma das 60 dezenas. Dezenas que saíram mais ganham peso um pouco maior, e cada Virada conta como 20 concursos comuns. Depois, os jogos são sorteados respeitando esses pesos.

| Modelo | O que é | Situação |
|---|---|---|
| M1 | 60 pesos, sem peso extra da Virada | Treinado em 25/12, para comparação |
| **M1-V** | **M1 com peso 20 para a Virada** | **Treinado em 25/12. Gerou os jogos** |
| M2 | Outro modelo estatístico, parecido com o M1 | Programado, sem treino oficial |
| M3 e M5 | Redes LSTM, que olham os 20 concursos anteriores | Programadas, sem treino oficial |
| M4 | Rede LSTM mais complexa | Programada, lenta demais para treinar hoje |

**Dados usados:** 3.074 concursos, do 1 (10/03/1996) ao 3074 (24/10/2026), com 17 Viradas (2009 a 2025). Os sorteios posteriores a 24/10/2026 não entraram, porque os dados foram congelados para o experimento.

## 4. A placa de vídeo foi usada?

Sim. O log registra a GPU detectada no treino do M1, no do M1-V e no treino final. Como o modelo é leve, parte do trabalho ficou no processador. O log não registra a porcentagem de uso da placa. Num teste de tempo das redes neurais, na mesma tarde, o uso observado foi de 73%.

## 5. Precisa treinar mais?

**Para os jogos de 2026, não.**

- O modelo final usou todos os 3.074 concursos.
- Foram 6 passadas pelos dados. Esse número veio de 33 ajustes de teste, que mostraram onde o modelo parava de melhorar.
- Treinar mais só faria o modelo decorar o passado.
- Gerar de novo depois de ver os jogos invalidaria o teste.

Só faz sentido treinar de novo para a Virada de 2027 ou para terminar a parte científica.

## 6. Linha do tempo

### 04/11/2026: nasce o projeto
- Especificação, estrutura de pastas e dados oficiais da Caixa.
- Leitura e conferência dos dados, com testes automáticos.

### 05/11/2026: os modelos são programados
- Regras do experimento escritas antes de qualquer resultado.
- Modelos M1, M2, M3, M4 e M5 programados e testados.
- Programa de treino criado e ambiente separado para o TensorFlow.

### 06/11/2026: placa de vídeo e primeiro teste
- Primeira geração de 10 jogos, às 10h39. Foi **descartada**: usou o M1, mas não registrou o código do arquivo do modelo, a configuração nem a versão do programa.
- Documentos reunidos em `spec/PROJECT_SPEC.md`.
- Auditoria da RTX 4050 no WSL2.

### 07/11/2026: documentação
- README reescrito e alinhado à especificação.
- Último commit antes da pausa: `99b1e52`, às 14h46.

### 20/11/2026: mudanças que não foram salvas em commit
- Novo ambiente oficial de GPU (`mega-virada-gpu`).
- Avaliação, geração e testes de sanidade reescritos.
- Um relatório declarou os testes aprovados, mas eles não verificavam o que prometiam.
- O programa de treino ficou quebrado.

### 25/12/2026: conserto, treino e jogos

| Hora | O que aconteceu |
|---|---|
| 12h14 | Diagnóstico pronto: ambiente bom, programa de treino quebrado |
| 12h15 a 12h36 | Backup. A diferença no arquivo de dados era só quebra de linha |
| 13h40 | Programa de treino consertado e dados congelados |
| 13h45 a 15h42 | Teste de tempo: M3 leva 6,7 min por ajuste; M4 passou de 1h50 sem terminar |
| 16h29 | Novos testes de sanidade |
| 17h21 | Revisão descobre que o M1 **não dava peso nenhum à Virada** |
| 17h22 | Corrigido: o embaralhamento não atingia os dados de avaliação |
| 17h53 | Criado o M1-V. Corrigido vazamento no ponto de partida do modelo |
| 18h35 a 19h45 | Auditoria do código e correções finais |
| 20h26 a 20h48 | Sanidades: 0 vitórias em 20 no M1 e 0 em 20 no M1-V. **Aprovado** |
| 20h49 a 21h16 | Treino de teste do M1: 33 ajustes |
| 21h18 a 21h37 | Treino de teste do M1-V: 33 ajustes |
| 21h38 a 21h39 | Treino final do M1-V e geração dos 10 jogos |
| 21h42 | Jogos registrados no Git |

## 7. Decisões tomadas

| Decisão | Motivo |
|---|---|
| Congelar os dados no concurso 3074 | Todos os testes usarem exatamente a mesma base |
| Cada Virada vale 20 concursos comuns | Dar destaque à Virada (10% de influência) sem só copiar 17 sorteios |
| Usar o M1-V para gerar os jogos | Atende ao objetivo, é rápido e foi escolhido antes dos resultados |
| Manter o M1 sem peso na parte científica | Não mudar as regras escritas em novembro |
| Gerar uma única vez, com a seed 42 | Impedir a escolha dos jogos "mais bonitos" |
| Gerar antes do veredito científico | O sorteio é em 31/12 e as redes neurais não ficariam prontas |
| Deixar M3, M4 e M5 para depois | Não mudam os jogos e exigem muitas horas de GPU |

Detalhes técnicos: emendas E-001 a E-005 em `spec/PROJECT_SPEC.md`.

## 8. Problemas encontrados e corrigidos

| Problema | Consequência se passasse |
|---|---|
| Programa de treino quebrado | Nenhum modelo treinaria |
| Modelo do Teste A treinado com os dados da própria prova | Resultado bom, mas falso |
| M1 via os dados de validação no ponto de partida | O treino parava cedo, pelo motivo errado |
| Teste de embaralhamento incompleto | Aprovação sem valor |
| M1 sem peso para a Virada | O objetivo do projeto não seria cumprido |
| Arquivos fora do commit | Ninguém conseguiria repetir o resultado |

## 9. O que os resultados dizem

Cada modelo foi testado nas 11 Viradas de 2015 a 2025, sempre treinando só com concursos anteriores. Perda menor é melhor.

| | Perda média | Melhor que o acaso em |
|---|---|---|
| Puro acaso | 17,729 | |
| M1 | 17,666 | 6 de 11 Viradas |
| M1-V | 17,708 | 5 de 11 Viradas |

As diferenças são pequenas e cabem na sorte. **Não há evidência de previsão.**

**O modelo quase não mudou os jogos.** Com a mesma seed 42 e sem modelo nenhum, 48 das 60 dezenas seriam iguais, e as outras 12 mudariam em 1 unidade. Pelo mesmo motivo, os jogos descartados de 06/11 são parecidos com os atuais: 52 das 60 dezenas são iguais.

## 10. O que ainda falta

Nada disso muda os jogos de 2026.

1. Conferir os acertos depois do sorteio de 31/12/2026.
2. Opcional: acelerar o M4, que hoje levaria mais de 9 dias.
3. Opcional: validar e treinar M2, M3, M4 e M5.
4. Opcional: rodar o Teste A, com 300 concursos, e emitir o veredito científico.

## 11. Cuidados

- Não alterar nem apagar `artifacts/prospectivo_2026`.
- Não gerar novos jogos para substituir estes.
- Não usar os jogos de 06/11/2026.
- Os commits de 25/12 estão só neste computador, no branch `fase2-checkpoint-20261225`. Ainda não foram enviados ao GitHub.

## 12. Glossário

- **Seed:** número que fixa o sorteio do computador, para o resultado poder ser repetido.
- **Época:** uma passada completa pelos dados no treino.
- **Vazamento:** o modelo ver, sem querer, a resposta que deveria prever.
- **Sanidade:** teste que procura vazamento usando dados embaralhados.
- **Walk-forward:** treinar com o passado e testar no concurso seguinte, ano a ano.
- **Commit:** versão salva do projeto, com data e hora.
- **LSTM:** tipo de rede neural que analisa sequências.
