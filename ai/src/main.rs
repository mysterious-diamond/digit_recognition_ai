use rand::seq::SliceRandom;
use rand_distr::{Distribution, Normal};
use std::{error::Error, fs::File, io::Read};
use tokio::net::windows::named_pipe::{NamedPipeServer, ServerOptions};

fn load_mnist_images(path: &str) -> Vec<Vec<f32>> {
    let mut file = File::open(path).expect("Couldn't open file");
    let mut buf = [0u8; 4];

    file.read_exact(&mut buf).unwrap();
    file.read_exact(&mut buf).unwrap();
    let count = u32::from_be_bytes(buf) as usize;
    file.read_exact(&mut buf).unwrap();
    file.read_exact(&mut buf).unwrap();

    let mut images = Vec::new();
    for _ in 0..count {
        let mut pixels = [0u8; 784];
        file.read_exact(&mut pixels).unwrap();
        images.push(pixels.iter().map(|&p| p as f32 / 255.0).collect());
    }
    images
}

fn load_mnist_labels(path: &str) -> Vec<u8> {
    let mut file = File::open(path).expect("Couldn't open file");
    let mut buf = [0u8; 4];

    file.read_exact(&mut buf).unwrap();
    file.read_exact(&mut buf).unwrap();
    let count = u32::from_be_bytes(buf) as usize;

    let mut labels = vec![0u8; count];
    file.read_exact(&mut labels).unwrap();
    labels
}

struct AI {
    hidden_layer_neurons: usize,

    first_layer_weights: Vec<f32>,
    first_layer_bias: Vec<f32>,
    second_layer_weights: Vec<f32>,
    second_layer_bias: Vec<f32>,
    output_layer_weights: Vec<f32>,
    output_layer_bias: Vec<f32>,
}

fn initialize_weights(input_size: usize, output_size: usize) -> Vec<f32> {
    let mut result: Vec<f32> = vec![0.0; output_size * input_size];
    let normal = Normal::new(0.0, (2.0f32 / input_size as f32).sqrt())
        .expect("Couldn't make normal distribution");
    for i in 0..output_size {
        for j in 0..input_size {
            result[i * input_size + j] = normal.sample(&mut rand::rng());
        }
    }

    result
}

fn calculate_layer_activations(
    previous_layer_activations: &[f32],
    layer_weights: &[f32],
    layer_bias: &[f32],
    input_size: usize,
    output_size: usize,
    use_relu: bool,
) -> Vec<f32> {
    let mut layer_activations: Vec<f32> = Vec::new();
    for i in 0..output_size {
        let mut result: f32 = (*layer_bias)[i];
        for j in 0..input_size {
            result += (*layer_weights)[i * input_size + j] * (*previous_layer_activations)[j];
        }
        result = if result > 0.0 || !use_relu {
            result
        } else {
            0.0
        };
        layer_activations.push(result);
    }

    layer_activations
}

impl AI {
    pub fn new() -> AI {
        let hidden_layer_neurons: usize = 256;
        let first_layer_weights: Vec<f32> = initialize_weights(28 * 28, hidden_layer_neurons);
        let second_layer_weights: Vec<f32> =
            initialize_weights(hidden_layer_neurons, hidden_layer_neurons);
        let output_layer_weights: Vec<f32> = initialize_weights(hidden_layer_neurons, 10);

        let first_layer_bias: Vec<f32> = vec![0.0; 256];
        let second_layer_bias: Vec<f32> = vec![0.0; 256];
        let output_layer_bias: Vec<f32> = vec![0.0; 10];

        AI {
            hidden_layer_neurons,
            first_layer_weights,
            first_layer_bias,
            second_layer_weights,
            second_layer_bias,
            output_layer_weights,
            output_layer_bias,
        }
    }

    pub fn forward(&self, data: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>, u8) {
        let first_layer: Vec<f32> = calculate_layer_activations(
            data,
            &self.first_layer_weights,
            &self.first_layer_bias,
            784,
            self.hidden_layer_neurons,
            true,
        );

        let second_layer: Vec<f32> = calculate_layer_activations(
            &first_layer,
            &self.second_layer_weights,
            &self.second_layer_bias,
            self.hidden_layer_neurons,
            self.hidden_layer_neurons,
            true,
        );

        let output_layer: Vec<f32> = calculate_layer_activations(
            &second_layer,
            &self.output_layer_weights,
            &self.output_layer_bias,
            self.hidden_layer_neurons,
            10,
            false,
        );

        let mut id: u8 = 0;
        let mut max: f32 = output_layer[0];
        for (i, val) in output_layer.iter().enumerate() {
            if *val > max {
                id = i as u8;
                max = *val;
            }
        }

        (first_layer, second_layer, output_layer, id)
    }

    pub fn train(&mut self, data: &[f32], target: u8) {
        let learning_rate: f32 = 0.01;
        let (first_layer_activations, second_layer_activations, output_layer_activations, _) =
            self.forward(data);

        let mut second_layer_weights: Vec<f32> =
            vec![0.0; self.hidden_layer_neurons * self.hidden_layer_neurons];
        let mut second_layer_bias: Vec<f32> = Vec::new();
        let mut output_layer_weights: Vec<f32> = vec![0.0; 10 * self.hidden_layer_neurons];
        let mut output_layer_bias: Vec<f32> = Vec::new();

        // Output layer error
        let mut output_error: Vec<f32> = Vec::new();
        for (i, activation) in output_layer_activations.iter().enumerate() {
            output_error.push(2.0 * (activation - if i == target as usize { 1.0 } else { 0.0 }));
        }

        for (i, error) in output_error.iter().enumerate() {
            for (j, activation) in second_layer_activations.iter().enumerate() {
                output_layer_weights[i * self.hidden_layer_neurons + j] = self.output_layer_weights
                    [i * self.hidden_layer_neurons + j]
                    - error * activation * learning_rate;
            }

            output_layer_bias.push(self.output_layer_bias[i] - error * learning_rate);
        }

        // Second layer error
        let mut second_layer_error: Vec<f32> = Vec::new();
        for (j, activation) in second_layer_activations.iter().enumerate() {
            let mut sum: f32 = 0.0;
            for (i, error) in output_error.iter().enumerate() {
                sum += error * self.output_layer_weights[i * self.hidden_layer_neurons + j];
            }

            second_layer_error.push(sum * if *activation > 0.0 { 1.0 } else { 0.0 });
        }

        for (i, error) in second_layer_error.iter().enumerate() {
            for (j, activation) in first_layer_activations.iter().enumerate() {
                second_layer_weights[i * self.hidden_layer_neurons + j] = self.second_layer_weights
                    [i * self.hidden_layer_neurons + j]
                    - error * activation * learning_rate;
            }

            second_layer_bias
                .push(self.second_layer_bias[i] - second_layer_error[i] * learning_rate);
        }

        // First hidden layer error
        let mut first_layer_error: Vec<f32> = Vec::new();

        for (j, activation) in first_layer_activations.iter().enumerate() {
            let mut sum: f32 = 0.0;
            for (i, error) in second_layer_error.iter().enumerate() {
                sum += error * self.second_layer_weights[i * self.hidden_layer_neurons + j];
            }
            first_layer_error.push(sum * if *activation > 0.0 { 1.0 } else { 0.0 });
        }

        for (i, error) in first_layer_error.iter().enumerate() {
            for (j, activation) in data.iter().enumerate() {
                self.first_layer_weights[i * 784 + j] -= error * activation * learning_rate;
            }
            self.first_layer_bias[i] -= error * learning_rate;
        }

        self.second_layer_weights = second_layer_weights;
        self.second_layer_bias = second_layer_bias;
        self.output_layer_weights = output_layer_weights;
        self.output_layer_bias = output_layer_bias;
    }
}

async fn await_pipe_connection() -> Result<NamedPipeServer, Box<dyn Error>> {
    let pipe = ServerOptions::new().create(r"\\.\pipe\digit-ai")?;

    println!("Waiting for connection..");
    pipe.connect().await?;

    Ok(pipe)
}

#[tokio::main]
async fn main() {
    let mut ai: AI = AI::new();
    let data: Vec<Vec<f32>> = load_mnist_images("./MNIST_data/train-images.idx3-ubyte");
    let labels: Vec<u8> = load_mnist_labels("./MNIST_data/train-labels.idx1-ubyte");
    println!("Loaded {} images and {} labels", data.len(), labels.len());
    for epoch in 0..20 {
        for (i, case) in data.iter().enumerate() {
            ai.train(case, labels[i]);
            println!("Finished training step {}, epoch : {}", i, epoch);
        }

        let mut shuffled_indexes: Vec<usize> = (0..labels.len()).collect();
        shuffled_indexes.shuffle(&mut rand::rng());

        let mut new_data: Vec<Vec<f32>> = Vec::new();
        let mut new_labels: Vec<u8> = Vec::new();
        for index in shuffled_indexes {
            new_data.push(data[index].clone());
            new_labels.push(labels[index]);
        }
    }

    println!("Output layer bias: {:?}", ai.output_layer_bias);

    let pipe: NamedPipeServer = await_pipe_connection()
        .await
        .expect("Couldn't make pipe connection. \nStopping Program...");

    let mut buffer = vec![0; 784 * 4];
    loop {
        pipe.readable()
            .await
            .expect("Error while waiting for pipe to be readable. \nStopping Program...");

        match pipe.try_read(&mut buffer) {
            Ok(0) => break,
            Ok(n) => {
                println!("Bytes received : {}", n);
                let float_data: Vec<f32> = buffer[..n]
                    .chunks_exact(4)
                    .map(|chunk| {
                        let array: [u8; 4] = chunk.try_into().expect("Couldn't get data correctly");
                        f32::from_le_bytes(array)
                    })
                    .collect();
                let (_, _, _, res) = ai.forward(&float_data);
                println!("AI said : {}", res);
            }
            Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => continue,
            Err(err) if err.kind() == std::io::ErrorKind::BrokenPipe => break,
            Err(err) => {
                panic!(
                    "Error while trying to read input from pipe. {}\n Stopping Program...",
                    err
                );
            }
        }
    }

    println!("Disconnecting pipe");
    let _ = pipe.disconnect();
}
