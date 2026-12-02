# Piloto do método de Lima et al. (2026)

Protocolo experimental para revisão.

## Objetivo

O piloto reimplementa o método de Lima et al. (2026) e responde a duas perguntas. Como raspagem direta e busca na web assistida por modelo se comparam em cobertura e tempo de detecção? Para uma versão conhecida do edital, como a recuperação vetorial e a leitura integral se comparam na correção dos campos, no suporte da evidência e no custo?

O desenho escolhido inclui os dois contrastes na primeira rodada, em ensaios pareados separados. Um ensaio de coleta isolado exigiria menos anotação e deixaria em aberto o efeito da seleção de trechos. O piloto tem caráter exploratório. A avaliação separada de aquisição e extração segue a distinção metodológica de Cohen e Hage-Youssef. [Método de Lima](../refs/lima_2026/lima_2026.md#2-método) · [Cohen e Hage-Youssef, seção 6.1](../refs/cohen_2026/cohen_2026.md#61-methodology)

## Ensaio 1 — Raspagem direta e Web Search da OpenAI

**População e unidade de análise.** Acompanhar CNPq, CAPES, Royal Society e TWAS (*The World Academy of Sciences*), as mesmas quatro fontes do Ensaio 2. Delimitar antes da coleta as páginas e seções oficiais de chamadas de cada fonte. A unidade é uma publicação oficial elegível de novo edital, retificação ou reabertura formal, inclusive quando publicada apenas em HTML. Na Royal Society e na TWAS, a unidade equivalente ao edital é a rodada de candidatura de um programa. Vincular cada retificação ou reabertura ao edital original. Contar uma vez por ramo cada publicação na cobertura geral, inclusive quando houver espelhos ou divulgação em mais de um portal, como nas rodadas conjuntas TWAS–CNPq. Registrar os portais em que ocorreu a divulgação. Registrar substituições silenciosas de arquivos como ocorrências adicionais, fora da métrica principal de descoberta.

**Janela de inclusão.** Usar como marco a primeira publicação oficial que identifica a chamada ou a rodada e disponibiliza as regras aplicáveis em HTML ou em documento vinculado. Se um aviso prévio trouxer apenas a previsão de abertura, usar a data em que as regras da edição forem disponibilizadas. Registrar separadamente as datas de abertura e encerramento das inscrições. Retificações e reaberturas formais entram pela data da própria publicação, inclusive quando o edital original for anterior à janela.

Fixar a data de início antes da coleta. A janela abre às 00h e fecha às 00h, no fuso `America/Fortaleza`, 42 dias corridos depois. Incluir os atos publicados a partir do instante inicial e antes do fechamento. Encerrar o acompanhamento 72 horas após o fechamento. Durante essa extensão, manter a busca e a conferência para localizar publicações elegíveis da janela.

**Comparação.** Executar os dois ramos nas mesmas fontes e horários. A raspagem direta consulta páginas oficiais com `Requests` e `BeautifulSoup` e pode consultar endpoints oficiais públicos para listagens carregadas dinamicamente. O ramo de Web Search usa a ferramenta `web_search` da Responses API da OpenAI para a busca assistida por modelo. O modelo pode reformular consultas e selecionar páginas. Aplicar a mesma rotina de confirmação oficial e aquisição de documentos nos dois ramos após a descoberta. [Lima et al., seção 3.2.2](../refs/lima_2026/lima_2026.md#322-tecnologias-de-backend-núcleo-de-inteligência) · [Huang et al., seção 5](../refs/huang_2024/huang_2024.md#5-experiment) · [Web Search da OpenAI](https://developers.openai.com/api/docs/guides/tools-web-search)

**Registro das buscas.** Em cada rodada do Web Search, guardar o horário, a fonte, o idioma, o modelo, o prompt e a resposta da API. Registrar as chamadas da ferramenta, as consultas executadas quando retornadas pela API, as URLs consultadas e os títulos e URLs dos candidatos apresentados pelo modelo. Registrar o uso de tokens e as chamadas cobradas para calcular o custo da rodada. [Saídas do Web Search](https://developers.openai.com/api/docs/guides/tools-web-search#output-and-citations) · [URLs consultadas](https://developers.openai.com/api/docs/guides/tools-web-search#sources)

**Escopo operacional.** Usar o mesmo recorte de páginas oficiais nos dois ramos e na conferência independente. Creditar a descoberta ao Web Search quando a resposta identificar uma publicação específica, sua URL constar nas fontes consultadas ou nas citações da API e a rotina de confirmação verificar que ela pertence ao recorte oficial. Usar páginas genéricas apenas para reformular consultas na calibração.

| Fonte | Páginas e serviços a acompanhar |
| --- | --- |
| CNPq | Percorrer [Abertas para Submissão](https://www.gov.br/cnpq/pt-br/chamadas/abertas-para-submissao) e [Análise em Andamento](https://www.gov.br/cnpq/pt-br/chamadas/analise-em-andamento) até o fim da paginação. Acompanhar as páginas individuais pelo número e ano da chamada, inclusive se ela mudar de seção. Usar a data de atualização da página como sinal para conferir se houve um ato formal. |
| CAPES | Percorrer o portal de editais e acompanhar as páginas dos programas de fomento à pesquisa, de bolsas e de projetos de pesquisa. Identificar o ato pelo número e ano do edital e, quando houver várias chamadas no mesmo edital, pela rodada. Verificar se alterações nas páginas correspondem a atos formais sobre a oportunidade. [Portal de editais](https://www.gov.br/capes/pt-br/assuntos/editais-e-resultados-capes/) |
| Royal Society | Usar o catálogo de financiamento e o calendário para localizar as páginas dos programas. Identificar a oportunidade pelo programa e pela rodada ou edição. Conferir as regras da rodada e suas atualizações na página oficial. Usar as datas do calendário para registrar abertura e encerramento das inscrições. [Catálogo de financiamento](https://royalsociety.org/grants/) · [Calendário de candidaturas](https://royalsociety.org/grants/application-dates/) |
| TWAS | Usar as seções de auxílios à pesquisa, bolsas e prazos para localizar as páginas oficiais dos programas. Acompanhar chamadas próprias e conjuntas da TWAS e vincular cada publicação ao programa e à edição ou rodada. [Auxílios à pesquisa](https://www.twas.org/opportunities/research-and-project-grants) · [Bolsas](https://www.twas.org/opportunities/fellowships) · [Prazos](https://www.twas.org/opportunities/deadlines) |

**Consultas iniciais com a OpenAI.** Restringir a busca ao domínio de cada fonte com `filters.allowed_domains` e solicitar as URLs consultadas com `include=["web_search_call.action.sources"]`. Usar os termos da tabela como base de dois prompts por fonte e idioma, um para novos editais e outro para retificações e reaberturas. Pedir o título e a URL oficial de cada publicação específica. Iniciar a calibração sem filtro de data do buscador. A data oficial da publicação determina a entrada na janela. [Filtro de domínios](https://developers.openai.com/api/docs/guides/tools-web-search#domain-filtering)

| Fonte | Domínio | Novos editais | Retificações e reaberturas |
| --- | --- | --- | --- |
| CNPq | `gov.br` | `CNPq chamadas públicas de fomento à pesquisa` | `CNPq retificação reabertura alteração de cronograma de chamada pública` |
| CAPES | `gov.br` | `CAPES editais chamadas de fomento à pesquisa bolsas e projetos` | `CAPES retificação reabertura alteração de cronograma edital de pesquisa ou bolsa` |
| Royal Society | `royalsociety.org` | `Royal Society research grants fellowships calls for applications` | `Royal Society research grant fellowship round updates corrigenda deadline extensions` |
| TWAS | `twas.org` | `TWAS UNESCO research grants fellowships calls for applications` | `TWAS research grant fellowship call updates corrections deadline extensions` |

Na calibração, usar publicações anteriores à janela para verificar a paginação e distinguir nova chamada, atualização formal e página genérica. Conferir a vinculação entre editais e páginas de programas da CAPES, a identificação da rodada e a data de publicação de suas regras na Royal Society. Para CNPq e CAPES, confirmar a fonte e o recorte pela página oficial da chamada, dado o domínio de busca compartilhado. Antes da coleta, fixar as páginas, os endpoints e as regras de paginação da raspagem direta. Fixar também o modelo, os prompts por fonte e idioma, os domínios e os demais parâmetros do Web Search.

**Calendário das rodadas.** Executar os dois métodos uma vez por dia às 09h, no fuso `America/Fortaleza`, durante os 42 dias da janela e os três dias de acompanhamento. Fixar a data inicial após a calibração.

**Referência.** Fazer um inventário inicial e conferir diretamente os portais oficiais durante a janela e o acompanhamento, de forma independente das saídas dos ramos. Registrar o identificador, a URL oficial, a data e a hora de publicação quando disponíveis. Quando a fonte informar a data de publicação sem horário, usar o intervalo do dia no fuso da fonte. Quando a data for desconhecida, usar o intervalo entre a última conferência válida em que a publicação estava ausente e a primeira em que foi observada. Incluir a publicação quando todo o intervalo estiver dentro da janela. Registrar a elegibilidade como indeterminada quando o intervalo cruzar um dos limites da janela ou quando as observações forem insuficientes para estabelecer a inclusão. Incluir todas as publicações elegíveis no denominador da cobertura.

**Aquisição documental.** Na primeira conferência independente que confirmar a publicação, congelar o conjunto de PDFs oficiais que estabelecem as regras aplicáveis àquela versão. Guardar a URL e o hash de cada arquivo. Uma retificação posterior recebe registro próprio e seu próprio conjunto de referência. Quando a fonte publicar uma versão consolidada que substitua o edital anterior, incluir a versão consolidada e os anexos vigentes no conjunto da nova publicação.

| Fonte | PDFs que integram o conjunto de referência |
| --- | --- |
| CNPq | PDF da chamada, anexos que integram suas regras e retificações aplicáveis. [Página de chamada](https://www.gov.br/cnpq/pt-br/chamadas/todas-as-chamadas/chamadas-2025/chamada-no-16-2025) |
| CAPES | PDF do edital ou da chamada da rodada, anexos que integram suas regras e atos de alteração aplicáveis. [Exemplo de página com edital e alteração](https://www.gov.br/capes/pt-br/acesso-a-informacao/acoes-e-programas/bolsas/bolsas-e-auxilios-internacionais/encontre-aqui/paises/estados-unidos/programa-capes-purdue-para-projetos-conjuntos-de-pesquisa) |
| Royal Society | PDFs das regras da rodada, incluindo as *scheme notes* da edição aplicável, seus anexos normativos e atos de alteração em PDF. [Exemplo de programa com regras por edição](https://royalsociety.org/grants/research-grants/) |
| TWAS | PDFs da chamada, das diretrizes da edição e de alterações aplicáveis. Incluir documentos oficiais de parceiros quando a página da TWAS os vincular às regras da rodada. [Exemplo de chamada TWAS–FAPESP](https://www.twas.org/opportunity/twas-fapesp-postdoctoral-fellowship-programme-developing-countries) |

Contar aquisição completa quando o ramo tiver obtido todos os PDFs do conjunto confirmado até o fim do acompanhamento, 72 horas após o fechamento da janela. Aceitar um PDF obtido em outra URL com o mesmo hash da referência. Aceitar o reaproveitamento de um PDF obtido pelo próprio ramo quando o hash corresponder à versão de referência e o arquivo estiver vinculado à publicação detectada.

Classificar como falha de aquisição a falta de qualquer PDF do conjunto confirmado, inclusive quando o ramo jamais tiver detectado a publicação. Registrar o conjunto como indeterminado quando a referência não puder confirmar os arquivos aplicáveis ou a versão de um PDF obrigatório. Registrar como publicação só em HTML o caso em que as regras oficiais estão em HTML e o conjunto de PDFs aplicáveis está vazio. Esses casos integram a cobertura de descoberta e são relatados à parte na aquisição.

**Medidas.** A medida principal é a cobertura, calculada pela proporção de publicações da referência encontradas até o fim do acompanhamento. Contar na cobertura as publicações elegíveis encontradas após o fim das inscrições e registrar separadamente essas detecções. Medir a aquisição completa entre as publicações da referência com pelo menos um PDF e conjunto oficial de PDFs confirmado. Apresentar cobertura e aquisição por fonte e tipo de publicação, com contagens próprias para publicações só em HTML, elegibilidade indeterminada e conjuntos documentais indeterminados. Medir a proporção detectada em até 72 horas entre as publicações com horário oficial conhecido. Quando apenas a data estiver disponível, reportar o atraso em dias de calendário. Registrar os casos sem data, os falsos positivos, as falhas de download, a duração e o custo das rodadas. Preservar o caminho de descoberta e o horário da primeira detecção por ramo.

## Ensaio 2 — Recuperação vetorial e texto integral

**Amostra e pareamento.** Usar as mesmas 12 versões congeladas nos dois ramos. Selecionar três editais por fonte, com seis em português brasileiro (CNPq e CAPES) e seis em inglês (Royal Society e TWAS). Selecionar intencionalmente documentos variados, incluindo, quando disponíveis, cronogramas em tabela, retificações e casos que exigem OCR. Fixar a lista antes de observar resultados de extração. Manter chamada, anexos e retificações aplicáveis de cada versão e registrar suas URLs e hashes. A entrada do ensaio vem do acervo de referência e independe de qual ramo de coleta encontrou cada edital. O número de PDFs pode ser maior que 12.

**Preparação comum.** Converter cada versão uma vez, com preservação de página, seções e cabeçalhos de tabelas. A proposta é usar o mesmo Markdown estruturado nos dois ramos e aplicar OCR quando faltar texto legível. Registrar versões do conversor e do OCR. [Rietvelt, seção 9](../refs/rietvelt_2022/rietvelt_2022.md#section-9) · [De Moura Júnior et al.](https://aclanthology.org/2026.lrec-1.903/)

**Segmentação para recuperação.** Aplicar a mesma regra de corte a todos os tamanhos candidatos. O limite de tokens se aplica ao trecho montado, incluindo identificadores, cabeçalhos repetidos e a sobreposição quando aplicável.

| Tipo de bloco | Regra de corte |
| --- | --- |
| Texto corrido | Agrupar parágrafos consecutivos da mesma seção até o limite. Dividir entre frases um parágrafo que ultrapasse o limite sozinho. Dividir por tokens uma frase que ainda exceda o limite, preservando a ordem do texto. |
| Tabela | Dividir entre linhas e repetir em cada trecho os cabeçalhos necessários para interpretá-las. |
| Linha de tabela acima do limite | Dividir por grupos de células, repetindo o rótulo da linha e os cabeçalhos das colunas presentes. Se uma célula exceder o espaço disponível, dividir seu conteúdo entre frases e, se necessário, por tokens. |

Registrar o tamanho candidato como inviável para o edital quando o contexto estrutural indispensável, junto ao menor fragmento de conteúdo, exceder o limite.

**Calibração do tamanho dos trechos.** Selecionar oito editais históricos, dois por fonte, fora da amostra final. Incluir os anexos e as retificações aplicáveis. Variar a extensão dos documentos e incluir, quando disponíveis, cronogramas em tabelas, páginas que exijam OCR e prazos alterados por retificação. Fixar a lista antes de comparar os tamanhos.

Para cada edital, medir o total de tokens da versão e o comprimento dos blocos naturais. Para cada campo com valor definido, anotar os menores trechos que, em conjunto, sustentam o valor de referência. Incluir os cabeçalhos e as notas necessários para interpretar tabelas. Quando a evidência estiver em pontos separados, medir cada trecho individualmente e indicar quais trechos precisam aparecer juntos. Calcular os percentis 50, 75 e 90 do comprimento dos trechos de evidência, atribuindo o mesmo peso total a cada edital. Arredondar cada percentil para cima em múltiplos de 100 tokens e testar cada tamanho distinto uma vez.

Aplicar cada tamanho aos mesmos oito editais, mantendo três trechos recuperados por campo, as mesmas consultas e sobreposição zero no texto corrido. Considerar um campo coberto quando a união deduplicada dos trechos recuperados contiver ao menos um conjunto completo de evidências para o valor de referência. Registrar, por edital e tamanho, os campos cobertos, as perdas de evidência, os tokens do contexto e a fração do texto integral enviada.

Entre os tamanhos viáveis nos oito editais, selecionar o que cobrir mais pares de edital e campo. Entre tamanhos que cubram exatamente os mesmos pares, escolher o de menor mediana de tokens de contexto por edital. Se houver empate na cobertura total com perdas em campos diferentes, revisar as divergências antes de fixar o tamanho. Basear essa seleção nas anotações humanas e nos resultados da recuperação. Fixar o tamanho antes da avaliação dos 12 editais.

**Calibração da sobreposição.** Na condição de sobreposição zero, cada ocorrência do texto corrido pertence a um único trecho. Com o tamanho selecionado, comparar essa condição com sobreposição de 10% do tamanho do trecho, limitada a 100 tokens. Usar os mesmos oito editais, as mesmas consultas e três trechos recuperados por campo. Aplicar a mesma regra de repetição dos cabeçalhos de tabelas nas duas condições e contar esses cabeçalhos no limite de tokens de cada trecho.

Registrar os ganhos e as perdas de cobertura por edital e campo e os tokens do contexto recuperado. Contar todo o texto que permaneça repetido no contexto após a deduplicação por identificador de trecho. Adotar a sobreposição de 10% se ela aumentar o total de pares cobertos e se a soma dos tokens de contexto nos oito editais ficar abaixo da soma dos tokens do texto integral. Nos demais casos, usar sobreposição zero.

| Ramo | Entrada do modelo de extração |
| --- | --- |
| Recuperação vetorial de Lima | Segmentar com LangChain, gerar embeddings com `text-embedding-3-small` e recuperar os trechos da versão avaliada por similaridade de cosseno em PostgreSQL com `pgvector`. |
| Texto integral | Enviar todo o texto da mesma versão, na mesma representação e ordem documental, com o mesmo prompt. |

**Regra de recuperação.** Executar seis consultas vetoriais por versão, uma para cada campo. Preparar antes da calibração consultas fixas em português e inglês que nomeiem o campo e seus termos usuais. Usar as consultas no idioma da versão. Filtrar os trechos pela versão congelada antes de ranquear por similaridade de cosseno. O parâmetro `k` é o número máximo de trechos selecionados por consulta, antes da deduplicação. Selecionar até `k` trechos com maior similaridade e resolver empates pela ordem documental. Reunir os resultados, eliminar duplicatas pelo identificador do trecho e enviar os trechos em ordem documental em uma única chamada. Como são seis consultas, o contexto pode conter até 18 trechos distintos com `k=3` e até 30 com `k=5`.

Após fixar o tamanho dos trechos e a sobreposição, comparar `k=3` e `k=5` nos mesmos oito editais de calibração, mantendo as consultas e a segmentação. Para cada edital, medir a cobertura da evidência e contar os tokens do texto integral e dos dois contextos recuperados após deduplicação. Usar o mesmo contador de tokens nas três condições.

Adotar `k=3` como padrão. Usar `k=5` somente se recuperar evidência completa para pelo menos um par de edital e campo que `k=3` deixou sem cobertura suficiente e se a soma dos tokens de contexto com `k=5` nos oito editais ficar abaixo da soma dos tokens do texto integral. Documentar a justificativa e fixar um único `k` antes da avaliação dos 12 editais.

**Elaboração do prompt.** A configuração inicial usa a técnica *zero-shot*. A geração recebe apenas as instruções de extração, o esquema de saída e os blocos documentais. As instruções definem os seis campos e a precedência das retificações. O mesmo esquema JSON para editais em português e inglês usa os rótulos de Lima como chaves de extração. A ordem das chaves no arquivo é `título`, `órgão financiador`, `prazo de inscrição`, `área de conhecimento`, `valor do auxílio (ou bolsa)` e `valor do financiamento`. [Método de Lima](../refs/lima_2026/lima_2026.md#2-método) · [Resultados de Lima](../refs/lima_2026/lima_2026.md#33-métricas-de-desempenho-e-custo)

**Estrutura dos campos.** Cada chave do JSON contém `estado` e a lista `valores`. Cada item contém `valor` e uma lista `evidencias`, com `id_bloco` e `trecho` para cada citação literal no idioma original. Validar a estrutura da saída com o [JSON Schema do Ensaio 2](esquema-extracao.json).

| Estado da saída | Conteúdo de `valores` |
| --- | --- |
| `encontrado` | Um ou mais valores sustentados pelos blocos fornecidos. |
| `sem_evidencia_no_contexto` | Lista vazia. |
| `conflito` | Duas ou mais alternativas incompatíveis para o mesmo escopo quando a documentação deixa a divergência sem resolução. |

**Valor do auxílio (ou bolsa).** Registrar somente valores explicitamente indicados por projeto ou por bolsista, com a moeda e a modalidade aplicável. Aplicar a mesma definição no prompt e na rubrica de avaliação.

**Valor do financiamento.** Para este piloto, registrar o montante global de financiamento explicitamente indicado para a oportunidade avaliada, com a moeda informada. Aplicar a mesma definição no prompt e na rubrica de avaliação.

**Normalização e equivalências.** Aplicar as mesmas definições nas instruções de extração e na referência humana. Fixar as equivalências da rubrica antes de examinar as saídas.

| Campo | Registro e comparação |
| --- | --- |
| Título | Registrar o título oficial no idioma original, com o código quando fizer parte do título. Aceitar diferenças de espaços e capitalização que preservem o conteúdo. |
| Órgão financiador | Registrar cada entidade explicitamente identificada como financiadora ou cofinanciadora. Aceitar nome e sigla quando a equivalência constar da rubrica. |
| Prazo de inscrição | Registrar um item por prazo aplicável. Normalizar a data no formato `AAAA-MM-DD` e registrar hora, fuso, etapa e modalidade quando informados. Comparar cada prazo no seu escopo. |
| Área de conhecimento | Registrar cada área ou tema explicitamente elegível. Uma declaração de que todas as áreas são elegíveis é um valor definido. Aceitar equivalências de redação previstas na rubrica que preservem a abrangência. |
| Valor do auxílio (ou bolsa) | Registrar montante, moeda, unidade por projeto ou por bolsista e, quando informadas, modalidade e periodicidade. Comparar o valor com esses qualificadores. |
| Valor do financiamento | Registrar o montante global explícito da oportunidade e a moeda. Comparar o montante e seus qualificadores no escopo global. |

Nos campos monetários, usar `quantia`, `teto`, `piso` ou `faixa` e registrar separadamente se o valor é estimado. Registrar os limites inferior e superior de uma faixa. Representar montantes como texto decimal com ponto, como `"50000.00"`, e a moeda em campo próprio. Usar `null` para componentes opcionais que ficaram sem valor. Tratar como parcial a extração de uma data correta com omissão de hora explicitamente informada ou a extração de apenas um limite de uma faixa. Tratar como incorreta a extração de um teto como quantia fixa, pois altera o sentido do montante.

**Controles.** Validar o candidato `gpt-6-luna` com o esquema JSON em português e inglês durante a calibração. Usar nos dois ramos a mesma versão do modelo validado, as mesmas instruções de extração, o mesmo esquema de saída e o mesmo limite de resposta. Fixar os parâmetros antes da avaliação e registrar os tokens efetivamente consumidos em cada ramo. A entrada integral tem comprimento próprio. Quando ultrapassar a janela do modelo, registrar o caso como entrada inviável e reportar quantos pares puderam ser completados. Evitar truncamento silencioso. Figueroa-Gómez e Galpin variaram juntos o prompt e o orçamento de tokens. Este ensaio fixa o prompt e mede o consumo de cada estratégia de contexto. [Lima et al., seção 3.1](../refs/lima_2026/lima_2026.md#31-fluxo-de-execução) · [Figueroa-Gómez e Galpin, avaliação](../refs/figueroa-gomez_2025/figueroa-gomez_2025.md#evaluation)

**Referência humana.** Antes de consultar as saídas, fixar a referência dos 12 editais e a rubrica de avaliação. Anotar os seis campos usando as listas `valores` e `conflitos`. Para cada valor ou alternativa, registrar o valor normalizado, o documento, a página ou seção e o trecho que o sustenta. Na referência finalizada, duas listas vazias indicam ausência. A presença de alternativas em `conflitos` indica conflito documental sem resolução. Um campo está definido quando a lista `valores` está preenchida e `conflitos` está vazia. Fixar na rubrica as equivalências aceitas, como siglas oficiais e formatos de data. Aplicar a retificação quando ela alterar explicitamente a cláusula correspondente e submeter os casos ambíguos a uma segunda revisão. Havendo prazos ou valores distintos, registrar todos os aplicáveis com a etapa, a modalidade, a moeda ou o escopo correspondente. [Atributos de Lima](../refs/lima_2026/lima_2026.md#2-método) · [Protocolo de anotação de Rietvelt](../refs/rietvelt_2022/rietvelt_2022.md#section-c-1)

**Avaliação da correção.** Ocultar de quem avalia a identificação do ramo que gerou cada resposta. Aplicar as equivalências da rubrica e classificar os campos definidos na referência conforme a tabela.

| Classificação | Critério |
| --- | --- |
| Correta | O conjunto de valores e seus componentes coincide com a referência. |
| Parcial | A resposta fornece apenas parte dos valores ou componentes exigidos, todos compatíveis com a referência. |
| Incorreta | A resposta inclui valor ou componente incompatível com a referência ou usa o estado `conflito` em um campo definido. |
| Omitida | A resposta usa o estado `sem_evidencia_no_contexto`, com a lista `valores` vazia. |

A medida principal é a proporção de campos corretos entre os campos definidos na referência, incluindo respostas parciais, incorretas e omitidas no denominador. Contar `valor do auxílio (ou bolsa)` e `valor do financiamento` como campos distintos na medida principal. Calcular a proporção sobre as mesmas versões com saída válida nos dois ramos. Relatar separadamente as versões com pares inviáveis, incompletos ou inválidos, os preenchimentos indevidos de campos ausentes e o reconhecimento de conflitos documentais. Mostrar os resultados pareados por edital e campo, com as divergências entre os ramos. Tratar os resultados por fonte e idioma como descritivos para esta amostra. [Cohen e Hage-Youssef, métricas](../refs/cohen_2026/cohen_2026.md#614-evaluation-metrics-and-verification-process)

**Avaliação da evidência.** Verificar se o contexto enviado continha evidência suficiente para cada campo definido e se os trechos citados sustentam cada valor extraído. Aceitar trechos alternativos que sustentem a mesma informação. Avaliar o suporte da citação separadamente da correção do valor. [Auditoria de evidências de Miroyan et al.](../refs/miroyan_2026/miroyan_2026.md#e3-citation-attribution-analysis)

**Custo e tempo.** Medir tokens, custo e tempo da geração e, no ramo vetorial, também da indexação e da recuperação.

## Registros compartilhados

Proposta de persistência em banco relacional com identificador do edital, versão documental e resultado de cada execução. Identificar o edital pelo órgão e pelo código oficial, ou pela URL oficial quando não houver código. Usar o hash para identificar cópias de arquivos e vincular retificações ao edital correspondente. Conservar a proveniência por ramo e rodada, inclusive quando elas chegam ao mesmo PDF. A saída padronizada contém os seis campos definidos para o piloto, com seus estados, valores e evidências. [Extração e armazenamento de Lima](../refs/lima_2026/lima_2026.md#31-fluxo-de-execução)
