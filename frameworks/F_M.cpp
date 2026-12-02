#include <iostream>
#include <vector>
#include <algorithm>
#include <random>
#include <functional>
#include <numeric>
#include <cmath>
#include <cstdlib>
#include <numbers>

std::vector<double> Zscale(const std::vector<double>& data)
{
	// Scaling algorithm for data, using Standardization
	std::vector<double> result(data.size());
	if (data.empty()) { return result; }

	// Getting data set mean (greek letter Mu)
	double dataSum = std::accumulate(data.begin(), data.end(), 0.0);
	double Mu = dataSum / (double)data.size();

	// Getting population standard deviation(greek letter sigma)
	double Sigma_SIGMA = 0.0;
	for (double x : data)
	{
		Sigma_SIGMA += (x - Mu) * (x - Mu);
	}
	double Sigma = sqrt(Sigma_SIGMA / (double)data.size());

	// Division by zero guard
	if (Sigma == 0) { return result; }

	// Applying the Zscaling formula to the data and putting it in the result vector
	for (int i = 0; i < data.size(); i++)
	{
		result[i] = (data[i] - Mu) / Sigma;
	}
	return result;
}

double sigmoid(double x) {
	return 1.0 / (1.0 + std::exp(-x));
}

double random() {
	std::random_device rd;
	std::mt19937 gen(rd());
	std::uniform_int_distribution<> distr(-2, 2);
	return distr(gen);
}

double lossFunction(std::vector<double> p, std::vector<double> y)
{
	// Mean squared error
	// enter predictions in p and correct answers in y
	double summation = 0;
	for (int i = 0; i < p.size(); ++i) 
	{
		summation += (y[i] - p[i]) * (y[i] - p[i]);
	}
	return summation / p.size();
}

std::vector<std::vector<double>> Hadamard(std::vector<std::vector<double>>& a, std::vector<std::vector<double>>& b)
{
	std::vector<std::vector<double>> output;

	for (int i = 0; i < a.size(); ++i) 
	{
		for (int z = 0; z < a[i].size(); ++z) 
		{
			output[i][z] = a[i][z] * b[i][z];
		}
	}
	return output;
}

std::vector<std::vector<double>> Transpose(std::vector<std::vector<double>>& a) 
{
	std::vector<std::vector<double>> output;

	for (int i = 0; i < a.size(); ++i) 
	{
		for (int j = 0; i < a[i].size(); ++i) 
		{
			output[i][j] = a[j][i];
		}
	}
}

class Perceptron
{
public:
	// Perceptron bias
	double bias;
	// input weights
	std::vector<double> weights;
	int inputCount;
	// for training
	double gradient(double y, double yhat) 
	{
		
	}

	Perceptron(double weight, double Dbias, int inputnum) : bias(Dbias), inputCount(inputnum){
		weights.resize(inputnum);
		for (size_t i = 0; i < weights.size(); ++i) {
			weights.at(i) = random();
		}
	}

	double fire(std::vector<double> inputs) {
		double summation = 0;
		if (inputs.size() != inputCount) 
		{
			std::cerr << "Input vector size must be equal to input count!";
			std::exit(1);
		}
		summation = bias;
		for (int i : weights) {
			summation += weights[i] * inputs[i];
		}
		return summation;
	}

};

class MLP
{
private:
	double newWeight() 
	{
		
	}
public:
	size_t layerSize;
	size_t layerCount;
	size_t P_icount;
	double P_DefaultBias;
	double learningRate;
	// matrix of perceptrons
	std::vector<std::vector<Perceptron>> Neuron_M;
	MLP(size_t S, size_t C)
		: layerSize(S),
		layerCount(C),
		Neuron_M(layerCount, std::vector<Perceptron>(layerSize, Perceptron(random(), P_DefaultBias, P_icount)))
	{
	}

	std::vector<double> activate(std::vector<double> input_NS)
	{
		std::vector<double> input = Zscale(input_NS);
		std::vector<double> lastLayer_O;
		std::vector<double> replacer;

		for (int i = 0; i < Neuron_M.size(); ++i) 
		{
			lastLayer_O[i] = sigmoid(Neuron_M[0][i].fire(input));
		}
		for (int i = 1; i < Neuron_M.size(); ++i) 
		{
			for (int r = 0; r < Neuron_M[i].size(); ++r) 
			{
				replacer[r] = sigmoid(Neuron_M[i][r].fire(lastLayer_O));
			}
			lastLayer_O = replacer;
		}
		return lastLayer_O;
	}

	void train(std::vector<std::vector<double>> dataSet, int epochs) 
	{
		double error;
		std::vector<double> output;
		double originalWeight;
		for (int i = 0; i < epochs; ++i) 
		{
			output = activate(dataSet[i]);
			error = lossFunction(output, dataSet[i]);
			
		}
		
	}
};

int main() {
	return 0;
}

