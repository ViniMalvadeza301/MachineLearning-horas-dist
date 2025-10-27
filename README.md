# 🧠 Projeto de Regressão Linear Simples com TensorFlow.js

## 📘 Descrição

Este projeto demonstra o uso de **Machine Learning (Aprendizado de Máquina)** em **JavaScript**, utilizando a biblioteca **TensorFlow.js**.  
O objetivo é criar um modelo de **regressão linear simples** que aprenda a prever uma **distância percorrida** com base no **tempo (horas)**.

O modelo é treinado com dados simples e aprende a relação linear:
> **distância ≈ horas × 2**

---

## ⚙️ Tecnologias Utilizadas

- **Node.js** – Ambiente de execução do JavaScript.
- **TensorFlow.js** – Biblioteca para criar e treinar modelos de Machine Learning.

---

## 🧩 Conceitos Envolvidos

- **Regressão Linear:** técnica usada para prever valores numéricos com base em um padrão.
- **Tensor:** estrutura de dados do TensorFlow (semelhante a uma matriz).
- **Camada Densa (Dense Layer):** camada de neurônio totalmente conectada usada em modelos simples.
- **Função de Perda (Loss):** mede o erro entre a previsão e o valor real.
- **Otimizador (Optimizer):** ajusta os pesos do modelo para reduzir o erro (usamos SGD - Gradiente Descendente Estocástico).

---

## 🚀 Como Executar o Projeto

### 1️⃣ Instale o Node.js
Baixe e instale o [Node.js](https://nodejs.org).

### 2️⃣ Instale o TensorFlow.js
No terminal, digite:
```bash
npm install @tensorflow/tfjs
3️⃣ Crie o arquivo principal
Salve o código abaixo em um arquivo chamado index.js:

javascript
Copiar código
const tf = require('@tensorflow/tfjs');

async function run() {
    const horas = [1, 2, 3, 4, 5];
    const distancia = [2, 4, 6, 8, 10];

    const xs = tf.tensor2d(horas, [horas.length, 1]);
    const ys = tf.tensor2d(distancia, [distancia.length, 1]);

    const modelo = tf.sequential();
    modelo.add(tf.layers.dense({ inputShape: [1], units: 1 }));

    modelo.compile({
        optimizer: tf.train.sgd(0.01),
        loss: 'meanSquaredError'
    });

    console.log('Treinando modelo...');
    await modelo.fit(xs, ys, {
        epochs: 200,
        verbose: 0,
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                if ((epoch + 1) % 50 === 0) {
                    console.log(`Época ${epoch + 1}: loss = ${logs.loss.toFixed(4)}`);
                }
            }
        }
    });

    const entradaTeste = tf.tensor2d([3, 5, 10], [3, 1]);
    const pred = modelo.predict(entradaTeste);
    pred.print();

    const x12 = tf.tensor2d([12], [1, 1]);
    const y12 = modelo.predict(x12);
    console.log('Previsão para 12 horas: ');
    y12.print();

    const pesos = modelo.getWeights();
    console.log('Pesos aprendidos (w e b):');
    pesos[0].print();
    pesos[1].print();
}

run().catch(console.error);
4️⃣ Execute o projeto
No terminal:

bash
Copiar código
node index.js
📊 Saída Esperada
Exemplo de saída no console:

lua
Copiar código
Treinando modelo...
Época 50: loss = 0.0003
Época 100: loss = 0.0001
Época 150: loss = 0.0000
Época 200: loss = 0.0000
Tensor
    [[6.01],
     [10.00],
     [20.01]]
Previsão para 12 horas:
Tensor
    [[24.00]]
Pesos aprendidos (w e b):
Tensor
    [[1.999]]
Tensor
    [[0.001]]
🧠 O Que o Modelo Está Fazendo
Recebe dados de treino: (horas → distância).

Ajusta os pesos (w, b) para minimizar o erro entre previsão e valor real.

Aprende o padrão: distância = horas × 2.

Faz previsões para novos valores de horas.

🎯 Objetivo de Aprendizado
Entender os conceitos básicos de regressão linear e Machine Learning.

Aprender a criar, compilar e treinar um modelo simples com TensorFlow.js.

Compreender o papel de tensors, funções de perda e otimizadores.

📚 Autor
Projeto desenvolvido por Vinicius Carneiro
Atividade de aprendizado em Machine Learning com JavaScript (TensorFlow.js).
