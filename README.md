# Projetos-Python

Coleção de projetos práticos desenvolvidos em Python para estudar, demonstrar e aplicar conceitos de programação, automação, desenvolvimento web, programação orientada a objetos, manipulação de dados, APIs, persistência em banco de dados e integração com serviços externos.

O repositório reúne exercícios independentes separados por área de conhecimento. Os projetos podem ser utilizados como laboratório de aprendizagem, referência de implementação ou base para novas aplicações.

Repositório: [arthurresendes/Projetos-Python](https://github.com/arthurresendes/Projetos-Python)

## Índice

- [Descrição e objetivo](#descrição-e-objetivo)
- [Funcionalidades por área](#funcionalidades-por-área)
- [Stack tecnológica](#stack-tecnológica)
- [Estrutura do projeto](#estrutura-do-projeto)
- [Principais implementações](#principais-implementações)
- [Conhecimentos técnicos aplicados](#conhecimento-técnicos-aplicados)
- [Arquitetura e funcionamento](#arquitetura-e-funcionamento)
- [Como executar o projeto](#como-executar-o-projeto)
- [Configuração de APIs e credenciais](#configuração-de-apis-e-credenciais)
- [Testes e validações](#testes-e-validações)
- [Limitações técnicas](#limitações-técnicas)
- [Considerações finais](#considerações-finais)

## Descrição e objetivo

O objetivo principal deste repositório é praticar Python por meio de aplicações pequenas e independentes, com foco em problemas concretos. Cada pasta representa um projeto ou uma experiência isolada e não existe, em geral, uma dependência forte entre os diretórios.

Entre os objetivos demonstrados estão:

- Desenvolvimento de aplicações interativas por linha de comando.
- Construção de modelos orientados a objetos.
- Integração com APIs HTTP públicas e privadas.
- Manipulação de JSON e arquivos Excel.
- Produção de relatórios e visualizações com bibliotecas de dados.
- Persistência de dados em SQLite.
- Automação de interfaces gráficas e navegadores.
- Envio de mensagens, SMS e e-mails.
- Geração e manipulação de imagens, QR Codes, códigos de barras e PDFs.
- Consumo de dados de plataformas IoT.
- Implementação de validações de dados e regras de negócio.
- Organização de scripts em módulos e funções.

Não se trata de uma única aplicação monolítica. Os diretórios são unidades independentes que podem ser executadas separadamente.

## Funcionalidades por área

| Área | Funcionalidade demonstrada |
|---|---|
| APIs | Consulta de ações, cotações, tabelas de futebol e dados de filmes |
| Dados | Análise de vendas, notas escolares, conversão de moedas e exportação de Excel |
| POO | Modelagem de biblioteca, banco, imobiliária, tarefas, escola e jogo de cartas |
| Banco de dados | Criação de tabelas, consultas parametrizadas, inserção, atualização e exclusão |
| Automação | Commit no GitHub Desktop, preenchimento de formulários, mensagens e PDFs |
| Comunicação | Envio de e-mail, WhatsApp e SMS |
| Interface | Menus no terminal e interfaces Streamlit |
| Imagens | Remoção de fundo, QR Code e código de barras |
| IoT | Envio de dados simulados ao ThingSpeak e geração de relatórios |
| Persistência local | Arquivos SQLite, JSON e Excel |

## Stack tecnológica

### Linguagem

| Tecnologia | Utilização no projeto |
|---|---|
| Python | Linguagem utilizada em todos os scripts e módulos |
| SQL | Consultas realizadas diretamente por SQLite através de `sqlite3` |

### Manipulação e análise de dados

| Tecnologia | Utilização no projeto |
|---|---|
| pandas | Criação de DataFrames, leitura e escrita de arquivos Excel e agrupamentos |
| Matplotlib | Gráficos de barras e pizza |
| Plotly Express | Gráfico de linhas para dados climáticos |
| openpyxl | Uso indireto para leitura e escrita de arquivos Excel por meio do pandas |

### APIs e serviços HTTP

| Tecnologia | Utilização no projeto |
|---|---|
| requests | Requisições HTTP para APIs de ações, futebol, filmes, moedas e ThingSpeak |
| python-dotenv | Carregamento de credenciais em arquivos `.env` |
| BRAPI | Consulta de preços de ações |
| football-data.org | Consulta de competições e classificações |
| OMDb | Consulta de informações sobre filmes |
| AwesomeAPI | Consulta de cotação do dólar, euro e bitcoin |
| ThingSpeak | Recepção e exportação de dados climáticos |
| Twilio | Envio de mensagens SMS |
| Google ADK | Configuração de um agente com ferramentas CRUD |

### Interface e automação

| Tecnologia | Utilização no projeto |
|---|---|
| Streamlit | Interface web para o projeto de preenchimento de formulários |
| Selenium | Manipulação de navegador e preenchimento automático de formulário |
| PyAutoGUI | Automação de janelas, teclado e coordenadas da tela |
| pywhatkit | Envio instantâneo e programado de mensagens |
| pywin32 | Integração com o Microsoft Outlook no Windows |

### Persistência

| Tecnologia | Utilização no projeto |
|---|---|
| SQLite | Banco embarcado utilizado nos projetos de funcionários e validação de compras |
| JSON | Exportação de dados de produtos |
| Excel | Entrada e saída de dados tabulares |
| Arquivos PDF | Junção e geração de documentos |

### Imagens e documentos

| Tecnologia | Utilização no projeto |
|---|---|
| qrcode | Geração de QR Codes |
| python-barcode | Geração de códigos de barras EAN-13 |
| validators | Validação de URLs |
| withoutBG | Remoção de fundo de imagens |
| PyPDF2 | Leitura e junção de arquivos PDF |
| validate-docbr | Validação de CPF |

O repositório não possui um gerenciador central como `requirements.txt`, `pyproject.toml` ou `Pipfile`. Por esse motivo, as dependências devem ser identificadas a partir dos imports de cada script.

## Estrutura do projeto

```text
Projetos-Python/
├── .gitattributes
├── .gitignore
├── README.md
├── API_Acoes/
│   └── main.py
├── API_Football/
│   └── main.py
├── Acessa_portfolio/
│   └── main.py
├── Automações/
│   ├── Commit_Desktop/
│   │   └── main.py
│   ├── Conversão_df/
│   │   ├── main.py
│   │   └── Treinamento.xlsx
│   ├── Mensagem_automatica/
│   │   └── main.py
│   ├── Preenche_forms/
│   │   └── main.py
│   └── merger_pdf/
│       ├── main.py
│       ├── exemplo1.pdf
│       ├── exemplo2.pdf
│       └── juncao.pdf
├── BiblioDev/
│   └── main.py
├── ChatBot_Banco/
│   ├── .adk/
│   │   └── session.db
│   ├── __init__.py
│   ├── agent.py
│   ├── banco.db
│   └── query.py
├── DataFrames/
│   ├── relatorio_ecommerce/
│   │   └── main.py
│   └── relatorio_escola/
│       └── main.py
├── Email_automatico/
│   └── main.py
├── Escolinha Jogos/
│   ├── escolinha.py
│   ├── forca.py
│   ├── gameNumbers.py
│   ├── gameRandomico.py
│   └── pedraPapelTesoura.py
├── Gerador_CodBarra_QrCode/
│   ├── main.py
│   ├── codigo_de_barras.png
│   └── qrcode.png
├── Importa Produtos/
│   ├── importacao.py
│   └── pagamento.json
├── Informações Filme/
│   └── filmes.py
├── Iot/
│   ├── Temperatura.py
│   ├── dados_thingspeak.xlsx
│   └── grafico_temperatura.png
├── Outros/
│   ├── POO/
│   │   ├── CardGame_Simulator.py
│   │   ├── escolaPOO.py
│   │   └── psicologaPOO.py
│   ├── Pandas+API/
│   │   ├── main.py
│   │   ├── Custos.xlsx
│   │   ├── Custos_dolar.xlsx
│   │   ├── Custos_euro.xlsx
│   │   └── Custos_bitcoin.xlsx
│   ├── exporta/
│   │   ├── main.py
│   │   ├── dados.json
│   │   └── dados.xlsx
│   ├── casoCriminal.py
│   ├── compra.py
│   ├── funcoes.py
│   ├── pesquisaSO.py
│   ├── pintarCasa.py
│   └── playStore.py
├── Retirar_Fundo_Imagem/
│   ├── main.py
│   ├── invencivel_com_fundo.jpg
│   └── invencivel_sem_fundo.png
├── SMS/
│   └── sms.py
├── Sistema bancario/
│   └── main.py
├── Sistema_Imobiliario/
│   └── main.py
├── To_Do/
│   └── toDoList.py
└── Valida_compra/
    ├── criacao.py
    ├── comando.py
    ├── compra.py
    └── compra.db
```

### Responsabilidade das principais áreas

#### `API_Acoes`

Implementa uma consulta de cotação de ações por meio da BRAPI.

O script lê um ticker informado pelo usuário, monta uma URL com o token configurado em variável de ambiente e extrai o preço atual e o nome completo da ação. A resposta é exibida no terminal.

Conhecimentos demonstrados:

- Requisições HTTP com `requests`.
- Uso de parâmetros e respostas em JSON.
- Variáveis de ambiente.
- Validação do status da requisição.
- Estruturação de entrada e saída no terminal.

#### `API_Football`

Consulta tabelas de futebol em cinco competições diferentes.

A implementação possui um menu, um filtro que converte a opção do usuário no código da competição e uma busca específica por time. Ao consultar uma tabela, o programa percorre a estrutura da resposta JSON e calcula o aproveitamento pela quantidade de pontos, jogos e máximo possível de pontos.

A API recebe a chave por meio do cabeçalho `X-Auth-Token`.

#### `Acessa_portfolio`

Automatiza a abertura do navegador Chrome e o acesso ao portfólio.

O script combina pausas, atalhos de teclado e coordenadas fixas da tela. Esse modelo depende das posições dos elementos no monitor e não utiliza um navegador controlado por seletores, como o Selenium.

Conhecimentos demonstrados:

- Automação da interface gráfica.
- Uso de coordenadas absolutas.
- Controle de teclado e janela.
- Temporalização de ações.

#### `Automações`

Concentra exemplos de automação voltados a diferentes ferramentas.

- `Commit_Desktop`: utiliza PyAutoGUI para abrir o GitHub Desktop e executar ações visuais de atualização e commit. As posições dos elementos são específicas do ambiente configurado.
- `Conversão_df`: lê uma planilha do Excel, executa operações relacionadas ao DataFrame e mantém como exemplo os dados utilizados.
- `Mensagem_automatica`: demonstra mensagens instantâneas, mensagens agendadas e envio de e-mail com `pywhatkit`.
- `Preenche_forms`: combina Streamlit e Selenium para receber dados em uma interface web e preenchê-los automaticamente em um formulário externo.
- `merger_pdf`: utiliza `PyPDF2.PdfMerger` para concatenar documentos PDF existentes.

#### `BiblioDev`

Implementa um pequeno sistema de biblioteca em memória.

A classe `Livro` usa atributos privados e fornece getters e setters para consultar e alterar o estado de disponibilidade. O menu permite cadastrar, listar, emprestar, devolver e remover livros.

Os registros são armazenados em uma lista enquanto o processo está ativo. Encerrar o script elimina os dados não persistidos.

#### `ChatBot_Banco`

Implementa um agente para operações CRUD sobre uma tabela SQLite.

O projeto é dividido em duas responsabilidades:

- `agent.py`: configura o agente do Google ADK, suas instruções e suas ferramentas.
- `query.py`: cria a conexão SQLite e implementa criação, consulta, atualização e exclusão de funcionários.

O banco `banco.db` já está presente no repositório. A integração usa parâmetros `?` nas consultas para evitar que o valor informado seja concatenado diretamente ao SQL.

O diretório `.adk` contém uma base de sessão gerada pelo ambiente do Google ADK. Essa base não deve ser confundida com o arquivo principal do banco de dados.

#### `DataFrames`

Contém dois relatórios independentes:

- `relatorio_ecommerce`: cria um DataFrame de vendas, calcula o faturamento por produto, gera uma tabela dinâmica por data e categoria e apresenta um gráfico de pizza.
- `relatorio_escola`: cria dados de alunos e cursos, calcula média, máximas, mínimas e desvio padrão, além de filtrar reprovados e gerar gráficos.

A implementação usa variáveis globais nesses scripts como veículo para compartilhar o DataFrame entre funções. A abordagem é funcional, mas não representa uma arquitetura centralizada.

#### `Email_automatico`

Integra o Python ao Microsoft Outlook no Windows.

O script cria uma mensagem HTML, adiciona uma imagem como anexo embutido, define o destinatário e envia a mensagem pela aplicação Outlook instalada no sistema.

É necessário estar em ambiente Windows com Outlook configurado e com o módulo `pywin32` disponível.

#### `Escolinha Jogos`

É uma central de jogos educativos em terminal.

`escolinha.py` funciona como menu principal e importa os demais módulos:

- `forca.py`: jogo da forca.
- `gameNumbers.py`: operações e desafios numéricos.
- `gameRandomico.py`: lógica de adivinhação.
- `pedraPapelTesoura.py`: implementação do clássico pedra, papel e tesoura.

Os módulos são executados pelo mesmo menu, mas são pequenos scripts independentes.

#### `Gerador_CodBarra_QrCode`

Gera um código EAN-13 e um QR Code.

A entrada do código de barras é validada para conter exatamente 12 dígitos. Os arquivos são gravados na própria pasta em que o script é executado.

#### `Importa Produtos`

Consulta a cotação atual do dólar e calcula o valor importado de um produto.

Os dados informados pelo usuário são convertidos em JSON e gravados em `pagamento.json`. O projeto também aplica uma taxa fixa de 15% sobre o preço informado.

#### `Informações Filme`

Consulta a OMDb API pelo título exato de um filme.

A resposta pode conter metadados como título, ano, gênero, elenco e direção. A chave da API está presente diretamente no script.

#### `Iot`

Implementa o fluxo de coleta de dados climáticos simulados e envio ao ThingSpeak.

Primeiro, o usuário fornece temperatura base, umidade, pressão e vento. Os fatores são usados para calcular uma temperatura ajustada:

```text
temperatura ajustada =
temperatura base
- vento × 0.2
- umidade × 0.1
+ (pressão - 1000) × 0.05
```

Os dados são enviados por HTTP ao ThingSpeak. Quando o usuário encerra o processo, o script baixa os últimos registros em CSV, converte-os em DataFrame, cria um gráfico Plotly e exporta para Excel e PNG.

#### `Outros`

Reúne exercícios menores e demonstrações técnicas.

A subpasta `POO` contém modelos de escola, psicologia e simulação de jogo de cartas. A subpasta `Pandas+API` combina consulta de câmbio com conversão de valores em reais para dólar, euro e bitcoin. `exporta` demonstra a exportação de dados para JSON e Excel.

Os demais arquivos apresentam exercícios de lógica, funções, listas, regras básicas e manipulação de dados.

#### `Retirar_Fundo_Imagem`

Utiliza `withoutBG` para remover o fundo da imagem `invencivel_com_fundo.jpg` e salvar o resultado como `invencivel_sem_fundo.png`.

#### `SMS`

Envia uma mensagem SMS por meio da API do Twilio.

Todas as credenciais necessárias são obtidas de variáveis de ambiente.

#### `Sistema bancario`

Implementa contas bancárias em uma aplicação de terminal.

A classe `Conta` possui titular e saldo privados. Os métodos permitem sacar, depositar e transferir. A transferência modifica diretamente o saldo de outra instância de conta.

Os objetos são mantidos em uma lista durante a execução do programa.

#### `Sistema_Imobiliario`

Demonstra os principais conceitos de POO:

- Classe base `Imovel`.
- Herança em `Casa` e `Apartamento`.
- Encapsulamento do preço.
- Encapsulamento do condomínio.
- Sobrescrita de `descricao()`.
- Composição entre `Cliente`, `Corretor` e `Imovel`.
- Validação de orçamento e disponibilidade durante uma venda.

#### `To_Do`

Implementa uma lista de tarefas CRUD em memória.

A classe `Todo` encapsula a lista, adiciona tarefas, lista e atualiza registros por índice e remove itens.

#### `Valida_compra`

Implementa um fluxo de compra persistido em SQLite.

O banco contém três entidades principais:

- `pessoa`: comprador.
- `produto`: itens disponíveis.
- `pedido`: associação entre pessoa e produto.

O fluxo cadastra o comprador, valida o CPF, lista produtos, atualiza o estoque e registra o pedido.

## Principais implementações

### Sistema de operações bancárias com POO

Os dados de conta são encapsulados por meio de atributos privados e modificados através de métodos:

- `sacar`.
- `depositar`.
- `transferir`.
- `ver_saldo`.

Esse modelo impede que o código externo faça uma alteração direta no atributo privado da conta. Isso é evidenciado em `Sistema bancario/main.py`.

### Sistema imobiliário com herança e polimorfismo

A hierarquia começa em `Imovel` e especializa o modelo nas classes `Casa` e `Apartamento`.

Embora ambas herdem da estrutura comum, o método `descricao()` apresenta informações diferentes para cada tipo de imóvel. Durante a venda, o corretor verifica o orçamento do cliente e a disponibilidade do imóvel.

Arquivos envolvidos:

- `Sistema_Imobiliario/main.py`.

### Agente CRUD com Google ADK e SQLite

O fluxo é composto pelas seguintes etapas:

1. O usuário interage com o agente.
2. O agente identifica a operação solicitada.
3. Uma das funções registradas em `tools` é executada.
4. A função chama uma operação definida em `query.py`.
5. A operação executa SQL parametrizado no SQLite.
6. O agente retorna uma descrição textual do resultado.

Arquivos envolvidos:

- `ChatBot_Banco/agent.py`.
- `ChatBot_Banco/query.py`.
- `ChatBot_Banco/banco.db`.

### Consulta de dados esportivos

O usuário escolhe uma liga e recebe a posição dos times, seus pontos e seus resultados.

Para uma busca por time, o programa percorre todas as ligas suportadas e utiliza uma comparação parcial case-insensitive. Os dados também são usados para calcular o aproveitamento.

Arquivo envolvido:

- `API_Football/main.py`.

### Processamento de dados financeiros

A integração com a AwesomeAPI fornece cotação do dólar, euro e bitcoin. Os valores são associados aos preços de produtos carregados de uma planilha Excel.

O sistema produz novos DataFrames e salva arquivos separados para cada moeda. O mesmo princípio é aplicado em `Importa Produtos/importacao.py`, que gera um arquivo JSON com os cálculos realizados.

Arquivos envolvidos:

- `Outros/Pandas+API/main.py`.
- `Outros/Pandas+API/Custos.xlsx`.
- `Outros/Pandas+API/Custos_*.xlsx`.
- `Importa Produtos/importacao.py`.

### Relatórios com pandas e Matplotlib

Os relatórios demonstram uma sequência completa de processamento:

1. Criação de dados em um DataFrame.
2. Cálculo de novas colunas.
3. Ordenação e filtragem.
4. Agrupamento ou tabela dinâmica.
5. Contagem de ocorrências.
6. Produção de gráfico.

Arquivos envolvidos:

- `DataFrames/relatorio_ecommerce/main.py`.
- `DataFrames/relatorio_escola/main.py`.

### Persistência de compras em SQLite

O script `criacao.py` cria as tabelas. O `comando.py` concentra as operações de inserção, consulta e atualização. Por fim, `compra.py` coordena a interação com o usuário.

As consultas utilizam placeholders `?`, evitando interpolação direta dos valores em strings SQL.

Arquivos envolvidos:

- `Valida_compra/criacao.py`.
- `Valida_compra/comando.py`.
- `Valida_compra/compra.py`.

### Simulação de jogo de cartas

O arquivo `Outros/POO/CardGame_Simulator.py` demonstra uma modelagem mais extensa.

Os principais componentes são:

- Exceções específicas, como `ManaInsuficienteException` e `MaoCheiaException`.
- `Carta` como classe base.
- `CartaMagica` e `CartaCriatura` como especializações.
- `Baralho`, com compra e embaralhamento.
- `Mao`, com limite de cartas.
- `Jogador`, com vida, mana, campo e cemitério.
- `MesaJogo`, responsável por turnos e alternância entre jogadores.
- `CartaFactory`, responsável pela criação centralizada de cartas.

A implementação também utiliza `UUID` para identificar cartas e propriedades para expor estados internos sem permitir atribuições diretas em todos os atributos.

## Conhecimentos técnicos aplicados

### Python e tipagem

O projeto utiliza funções, classes, exceções, módulos, tipagem opcional e estruturas de dados nativas.

A tipagem aparece em vários projetos por meio de anotações como `str`, `int`, `float`, `list` e `pd.DataFrame`.

Benefícios:

- Melhora a leitura das interfaces das funções.
- Evidencia os tipos esperados em parâmetros e retornos.
- Facilita a compreensão da responsabilidade de cada método.

### Programação Orientada a Objetos

A POO é evidenciada principalmente em:

- `Sistema bancario/main.py`.
- `Sistema_Imobiliario/main.py`.
- `BiblioDev/main.py`.
- `To_Do/toDoList.py`.
- `Outros/POO/`.
- `Outros/POO/CardGame_Simulator.py`.

Os conceitos aplicados incluem:

- Encapsulamento.
- Atributos privados.
- Getters e setters.
- Herança.
- Polimorfismo.
- Composição.
- Métodos especiais como `__str__` e `__len__`.
- Exceções personalizadas.
- Uso de classes-fábrica.

### Organização modular

Apesar de não possuir uma arquitetura única, vários scripts foram organizados em funções independentes. Isso permite separar entrada do usuário, execução da regra de negócio e geração do resultado.

Exemplos:

- Menus de terminal.
- Funções responsáveis por consultar APIs.
- Funções responsáveis por criar DataFrames.
- Funções responsáveis por acessar SQLite.
- Funções responsáveis por gerar gráficos.

### Manipulação de dados

Pandas é usado para:

- Ler arquivos Excel.
- Criar DataFrames.
- Calcular médias e totais.
- Converter dados para gráficos.
- Filtrar registros.
- Ordenar resultados.
- Criar tabelas dinâmicas.
- Exportar planilhas.

Matplotlib e Plotly são utilizados para representar os dados visualmente.

### APIs REST e comunicação HTTP

Vários projetos demonstram o consumo de APIs REST por meio de `requests.get` e `requests.post`.

Os dados são lidos em JSON e transformados em estruturas Python como dicionários e listas. Algumas integrações usam variáveis de ambiente para manter credenciais fora do código.

### Banco de dados SQLite

Os projetos `ChatBot_Banco` e `Valida_compra` demonstram a criação de tabelas, inserções, consultas, atualizações e exclusões com SQLite.

A criação da chave primária e das relações é feita por SQL. Os comandos são executados com `sqlite3`, que é distribuído com o Python.

### Validação de dados

A validação aparece em vários contextos:

- Exatamente 12 dígitos para códigos EAN-13.
- CPF válido em `Valida_compra`.
- Opções numéricas em menus.
- URL válida no gerador de QR Code.
- Endereço de e-mail com domínio Gmail em uma automação.
- Entrada de salário, idade e orçamento.
- Verificação de orçamento e disponibilidade em vendas.

### Tratamento de exceções

Os projetos usam `try/except` para capturar entradas inválidas, erros de conversão e falhas inesperadas.

No simulador de cartas, exceções de domínio representam estados inválidos: mão cheia e mana insuficiente.

Esse conhecimento aparece de forma mais consistente em scripts interativos e menos em scripts que apenas demonstram integrações simples.

### Automação desktop e navegador

PyAutoGUI demonstra automação por coordenadas e teclado.

Selenium demonstra automação baseada em elementos HTML. Nesse projeto, elementos são encontrados por ID e CSS.

Streamlit recebe os dados em uma interface web antes de iniciar o Selenium.

### Automação documental e multimídia

PyPDF2 permite concatenar PDFs. Os módulos de imagens e códigos permitem gerar artefatos digitais em formato PNG. A integração com Outlook gera um e-mail HTML com imagem embutida.

### Processamento de JSON e Excel

JSON é utilizado tanto na exportação de produtos quanto na comunicação com APIs.

Excel é utilizado como entrada e saída de dados em análises financeiras, IoT e conversões de moeda.

## Arquitetura e funcionamento

A arquitetura do repositório é composta por projetos independentes de propósito educacional.

Não existe uma aplicação principal que importa todos os módulos. Cada diretório costuma conter um ponto de entrada próprio, normalmente em `main.py` ou em um script chamado pelo diretório.

Os padrões de organização observados são:

- Scripts monolíticos para demonstrações rápidas.
- Separação em menu e funções.
- Separação entre regras CRUD e interface do agente.
- Classes isoladas para modelagem de domínio.
- Scripts voltados exclusivamente à automação.
- Processos interativos de terminal.
- Interfaces simples com Streamlit.

As integrações externas são feitas diretamente nos scripts. Não há camada global de configuração, repositório ou serviços. Isso torna os projetos fáceis de executar individualmente, mas não garante reutilização ou manutenção equivalente a uma arquitetura corporativa.

## Como executar o projeto

Como cada diretório representa um projeto independente, não existe um único comando universal.

Pré-requisitos gerais:

- Python 3.10 ou superior recomendado.
- Acesso à internet para projetos que consultam APIs.
- Permissões adequadas para acessar banco de dados e arquivos.
- Dependências Python instaladas individualmente.
- Ambiente Windows para PyAutoGUI, pywhatkit, Outlook e algumas automações desktop.

### Clonar o repositório

```bash
git clone https://github.com/arthurresendes/Projetos-Python.git
cd Projetos-Python
```

### Criar ambiente virtual

No Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

No Linux ou macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### Instalar dependências comuns

Como o repositório não possui um arquivo central de dependências, uma instalação de exemplo pode incluir:

```bash
pip install requests python-dotenv pandas matplotlib plotly openpyxl
pip install selenium streamlit pyautogui pywhatkit
pip install PyPDF2 qrcode python-barcode validators
pip install twilio pywin32 validate-docbr withoutbg
```

O pacote usado pelo Google ADK deve ser instalado conforme a versão disponível no ambiente:

```bash
pip install google-adk
```

A biblioteca `google-adk` pode não estar disponível em todas as distribuições ou ambientes. Confirme a versão do SDK antes da instalação.

### Executar exemplos

Sistema bancário:

```bash
python "Sistema bancario/main.py"
```

Sistema imobiliário:

```bash
python Sistema_Imobiliario/main.py
```

Biblioteca:

```bash
python BiblioDev/main.py
```

Lista de tarefas:

```bash
python To_Do/toDoList.py
```

Central de jogos:

```bash
cd "Escolinha Jogos"
python escolinha.py
```

Consulta de ações:

```bash
python API_Acoes/main.py
```

Consulta de futebol:

```bash
python API_Football/main.py
```

Gerador de QR Code e código de barras:

```bash
python Gerador_CodBarra_QrCode/main.py
```

Relatório escolar:

```bash
python DataFrames/relatorio_escola/main.py
```

Relatório de e-commerce:

```bash
python DataFrames/relatorio_ecommerce/main.py
```

Relatório financeiro com API e Excel:

```bash
cd "Outros/Pandas+API"
python main.py
```

Importação de produto:

```bash
cd "Importa Produtos"
python importacao.py
```

Consulta de filme:

```bash
python "Informações Filme/filmes.py"
```

IoT:

```bash
python Iot/Temperatura.py
```

Simulação de cartas:

```bash
python Outros/POO/CardGame_Simulator.py
```

Streamlit com Selenium:

```bash
streamlit run Automações/Preenche_forms/main.py
```

Junção de PDFs:

```bash
cd "Automações/merger_pdf"
python main.py
```

Agente com Google ADK:

```bash
cd ChatBot_Banco
adk web
```

O comando `adk web` depende da instalação e da configuração do Google ADK. Não foi encontrado um arquivo de configuração de versões ou um comando documentado em arquivos do repositório, portanto ele deve ser validado no ambiente utilizado.

## Configuração de APIs e credenciais

### Arquivo `.env`

Alguns scripts carregam variáveis com `python-dotenv`. O arquivo `.env` está ignorado pelo Git.

As variáveis referenciadas diretamente no código são:

```text
AUTH_API_FOOTBAL
TOKEN_ACTIONS
CHANNEL_ID
READ_API_KEY
WRITE_API_KEY
USER_SID
AUTH_TOKEK_TWILIO
TO
FROM
```

Exemplo ilustrativo:

```dotenv
AUTH_API_FOOTBAL=sua_chave
TOKEN_ACTIONS=seu_token
CHANNEL_ID=seu_channel_id
READ_API_KEY=sua_chave_leitura
WRITE_API_KEY=sua_chave_escrita
USER_SID=seu_account_sid
AUTH_TOKEK_TWILIO=seu_auth_token
TO=numero_destino
FROM=numero_remetente
```

As variáveis reais devem ser obtidas nos respectivos provedores.

Observações:

- `AUTH_TOKEK_TWILIO` contém um possível nome com erro de grafia no código e deve ser criado exatamente com esse nome para que o script funcione.
- `AUTH_API_FOOTBAL` contém o mesmo nome usado pelo script de futebol.
- O script da OMDb possui uma chave fixa no código.
- Os scripts do Outlook possuem endereço e caminho de imagem fixos que precisam ser alterados no ambiente local.
- O script de WhatsApp contém placeholders como `+XXXXXXXXXXXXX`, `email_sender` e `senha_app`.

Não armazene credenciais reais em arquivos versionados.

### Banco de dados do projeto de compras

Para criar novamente o banco de compras, execute:

```bash
cd Valida_compra
python criacao.py
python compra.py
```

O script pressupõe que `compra.db` seja criado ou encontrado no diretório atual.

### Banco de dados do chatbot

O projeto já contém `ChatBot_Banco/banco.db`. Caso a tabela precise ser criada novamente, execute a função `criacao()` disponível em `query.py`.

Como o banco não é criado automaticamente em `agent.py`, é necessário garantir que a tabela `Funcionario` exista antes de usar as operações de inserção, consulta, atualização e exclusão.

## Considerações finais

Este repositório demonstra uma abordagem prática de aprendizado em Python. A diversidade de projetos permite avaliar competências em lógica de programação, POO, APIs, dados, SQLite, interfaces, automação e integração com sistemas externos.

Os exemplos não devem ser considerados uma suíte única de produção. Eles representam exercícios independentes com níveis diferentes de complexidade e maturidade arquitetural.

Os projetos mais fortes do ponto de vista técnico são:

- Chatbot CRUD com Google ADK e SQLite.
- Sistema imobiliário orientado a objetos.
- Simulador de jogo de cartas.
- Integrações com APIs de futebol, ações e cotações.
- Relatórios com pandas e bibliotecas de visualização.
- Sistema de compras com SQLite e validação de CPF.
- Automações com Selenium e Streamlit.

Esses projetos demonstram a capacidade de transformar requisitos simples em soluções executáveis, integrar bibliotecas, persistir dados e utilizar diferentes recursos do ecossistema Python.
