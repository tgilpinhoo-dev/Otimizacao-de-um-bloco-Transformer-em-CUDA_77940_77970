# Projeto 2 — compilação e execução

O código preserva as versões base e várias experiências. A GPU usada nas medições foi uma RTX 5070 Laptop (arquitetura CUDA 120), com CUDA Toolkit 13.4. As medições e limitações devem ser descritas no relatório; os resultados variam conforme o hardware e a carga.

## Compilação

Inicializar o submódulo Google Test, se necessário:

```text
git submodule update --init --recursive
```

Exemplo no Windows, num terminal de desenvolvimento do Visual Studio com CUDA e CMake disponíveis:

```text
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCOMPAR_CUDA_ARCHITECTURES=120
cmake --build build --target block_forward residual_forward_test gelu_forward_test layernorm_forward_test softmax_forward_test attention_forward_test
```

`120` é específico da GPU usada no projeto. Para outra GPU, indicar a arquitetura suportada pelo toolkit e pelo dispositivo através de `COMPAR_CUDA_ARCHITECTURES`; se omitido, usa-se a deteção do projeto, que deve ser verificada. São necessários cuBLAS e cuBLASLt; o CUB incluído no CUDA 13.4 requer C++17 e, com MSVC, o pré-processador conforme configurado no CMake. Outras versões de toolkit e hardware não foram verificadas nesta revisão.

## Testes

Executar os cinco programas em `bin/`: `residual_forward_test`, `gelu_forward_test`, `layernorm_forward_test`, `softmax_forward_test` e `attention_forward_test`. As versões 1 são as bases; os testes adicionais incluem dimensões e situações especiais. Os testes numéricos de LayerNorm imprimem também um diagnóstico face à CPU com tolerância 0,001: V3 e V5 excederam-na no caso de entrada perto de 10 000, embora a asserção desse teste diagnóstico compare com double usando limite 0,002.

## Pipeline

Exemplos no Windows:

```text
bin\block_forward.exe 1 gpu
bin\block_forward.exe -13 gpu
bin\block_forward.exe -23 gpu
bin\block_forward.exe -25 gpu
```

| Opção | Utilização |
|---|---|
| `1` | Pipeline de base, versões 1. |
| `-13` | Attention V6, LayerNorm V4, Residual e GELU V2; dados residentes na GPU. |
| `-14/-15/-16` | Mesmos kernels recentes, 1/2/4 streams, dados residentes na GPU. |
| `-17/-18/-19/-20` | Entrada e saída CPU↔GPU incluídas; pinned síncrona / pinned assíncrona 1/2/4 streams. Cópias CPU normal↔pinned fora da medição. |
| `-23/-24/-25/-26` | Como acima, mas inclui as cópias CPU normal↔pinned em cada pedido; alocação pinned é medida separadamente. |
| `-21/-22` | Experiências separadas: epílogo GELU cuBLASLt / fusão Residual + LayerNorm. Não são as configurações de referência. |
| `-27` | Experiência CUDA Graph: mesmas operações GPU-residentes da opção -14, com uma stream e dados já na GPU. Captura e instanciação são medidas à parte. |
| `-28` | CUDA Graph com uma stream, incluindo H2D e D2H; pedido medido inclui cópias CPU normal↔pinned. Captura e alocações pinned ficam fora do tempo por pedido. |

Todos os modos usam entrada sintética com seed 1234; a saída é comparada com a CPU e verificada para valores finitos. Os tempos GPU-residentes não são diretamente comparáveis com os que incluem transferências. Na Attention V6, a especialização usa HS=64; outras larguras usam a V4. O limite de sequência é `MAX_T=256`.

Os perfis Nsight são resultados experimentais, não fontes necessárias à compilação. O projeto não requer ficheiros de pesos treinados.
