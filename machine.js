const tf = require('@tensorflow/tfjs'); // requirimento da biblioteca tensorflow

async function run() {
    // relação a cada hora 2 vezes
    const horas = [1,2,3,4,5];
    const distancia = [2,4,6,8,10];

    // converter dados para tensors
    // tensors: generalização de um dado escalar multidimensional
    const xs = tf.tensor2d(horas, [horas.length, 1]);
    const ys = tf.tensor2d(distancia, [distancia.length, 1]);

    // cria um modelo de uma camada densa (regressão linear)
    const modelo = tf.sequential();
    modelo.add(tf.layers.dense({inputShape: [1], units: 1}));

    // criar otimização de erros para a regressão
    modelo.compile({optimizer: tf.train.sgd(0.01), loss: 'meanSquaredError'});

    console.log('Treinar modelo (poucas épocas 1050) ... ');

    await modelo.fit(xs, ys, {
        epochs: 1050,
        verbose: 0, // 0 = silêncio / se usar 1 consegue ver progresso
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                if ((epoch + 1) % 50 === 0) { // a cada 50 epocas printa
                    console.log(`Época ${epoch + 1}: loss = ${logs.loss.toFixed(4)}`);
                }
            }
        }
    });

    //Testar previsões
    const entradaTeste = tf.tensor2d([3,5,10], [3,1]); //horas 3 amostras 1 valor cada
    const pred = modelo.predict(entradaTeste);
    pred.print(); // imprime resultados

    // exemplo para prever 12 horas
    const x12 = tf.tensor2d([12], [1,1]);
    const y12 = modelo.predict(x12);
    console.log('Previsão para 12 horas (distância): ');
    y12.print();
    
}

run().catch(console.error);