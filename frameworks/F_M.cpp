#include <iostream>
#include <vector>
#include <algorithm>
#include <random>
#include <functional>
#include <numeric>
#include <cmath>
#include <cstdlib>
#include <numbers>

using matrix = std::vector<std::vector<double>>;
using tensor = std::vector<double>;

double sigmoid(double x) {
	return 1.0 / (1.0 + std::exp(-x));
}

matrix outerProduct(const tensor& a, const tensor& b) 
{
	matrix output;
	output.resize(a.size());
	for (int i = 0; i < a.size(); ++i) 
	{
		for (int j = 0; j < b.size(); ++j) 
		{
			output[i][j] = a[i] * b[j];
		}
	}
	return output;
}

tensor tensorPlusTensor(const tensor& a, const tensor& b) 
{
	tensor output;
	output.resize(a.size());
	for (int i = 0; i < a.size(); ++i) 
	{
		output[i] = a[i] + b[i];
	}
	return output;
}

tensor TensorMinusScalar(double a, const tensor& b) 
{
	tensor output;
	output.resize(b.size());
	for (int z = 0; z < b.size(); ++z)
	{
		output[z] = a - b[z];
	}
	return output;
}

tensor tensorTimesTensor(const tensor& a, const tensor& b) 
{
	tensor output;
	output.resize(a.size());
	for (int i = 0; i < a.size(); ++i) 
	{
		output[i] = a[i] * b[i];
	}
	return output;
}

tensor sigmoidPrimeTensor(tensor x) {
	tensor s;
	s.resize(x.size());
	for (int z = 0; z < x.size(); ++z)
	{
		s[z] = sigmoid(x[z]);
	}
	return tensorTimesTensor(s, TensorMinusScalar(1, s));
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

tensor matrixTensor(const matrix &a, const tensor &b) 
{
	tensor output(a.size(), 0);
	for (int i = 0; i < a.size(); ++i) 
	{
		for (int j = 0; j < a[i].size(); ++j) 
		{
			output[i] += a[i][j] * b[j];
		}
	}
	return output;
}

matrix Hadamard(matrix& a, matrix& b)
{
	matrix output;
	output.resize(a.size());
	for (int i = 0; i < a.size(); ++i) 
	{
		for (int z = 0; z < a[i].size(); ++z) 
		{
			output[i][z] = a[i][z] * b[i][z];
		}
	}
	return output;
}

tensor Hadamard(const tensor& a, const tensor& b)
{
	tensor output;
	output.resize(a.size());
	for (int z = 0; z < a.size(); ++z)
	{
		output[z] = a[z] * b[z];
	}
	return output;
}

matrix Transpose(matrix& a) 
{
	matrix output;
	output.resize(a.size());
	for (int i = 0; i < a.size(); ++i) 
	{
		for (int j = 0; j < a[i].size(); ++j) 
		{
			output[i][j] = a[j][i];
		}
	}
	return output;
}

tensor SubtractTensors(const tensor& a, const tensor& b)
{
	tensor output;
	output.resize(a.size());
	for (int z = 0; z < a.size(); ++z)
	{
		output[z] = a[z] - b[z];
	}
	return output;
}

matrix scalarMatrix(double a, const matrix& b) 
{
	matrix output;
	output.resize(b.size());
	for (int i = 0; i < b.size(); ++i) 
	{
		for (int j = 0; j < b[i].size(); ++j) 
		{
			output[i][j] = a * b[i][j];
		}
	}
}

matrix MatrixMinusMatrix(const matrix& a, const matrix& b) 
{
	matrix output;
	output.resize(a.size());
	for (int i = 0; i < a.size(); ++i) 
	{
		for (int j = 0; j < a[i].size(); ++j) 
		{
			output[i][j] = a[i][j] - b[i][j];
		}
	}
	return output;
}

class MLP
{
private:
	tensor activateLayer(tensor input, int layer) 
	{
		tensor output;
		tensor lastLayer_O;
		lastLayer_O = matrixTensor(weights[0], input);
		for (int i = 0; i < bias[0].size(); ++i)
		{
			lastLayer_O[i] += bias[0][i];
		}
		for (double& i : lastLayer_O)
		{
			i = sigmoid(i);
		}

		for (int a = 1; a < layer - 1; ++a)
		{
			lastLayer_O = matrixTensor(weights[a], lastLayer_O);
			for (int i = 0; i < bias[a].size(); ++i)
			{
				lastLayer_O[i] += bias[a][i];
			}
			for (double& i : lastLayer_O)
			{
				i = sigmoid(i);
			}
		}
		output = matrixTensor(weights[layer], lastLayer_O);
		for (int i = 0; i < bias[layer].size(); ++i)
		{
			output[i] += bias[layer][i];
		}
		for (double& i : output)
		{
			i = sigmoid(i);
		}
		return output;
	}
public:
	int layerCount;
	int Pcount;
	int Icount;
	std::vector<matrix> weights;
	matrix bias;
	double learningRate;

	MLP(int l, int p, int i, double learningRate) : layerCount(l), Pcount(p), Icount(i), learningRate(learningRate)
	{
		weights.resize(layerCount);
		for (matrix& i : weights) 
		{
			i.resize(Pcount);
			for (tensor& j : i) 
			{
				j.resize(Icount);
				for (double& x : j)
				{
					x = random();
				}
			}
		}
		bias.resize(layerCount);
		for (tensor& i : bias) 
		{
			i.resize(Pcount);
			for (double& j : i) 
			{
				j = random();
			}
		}
	}

	tensor activate(tensor input) 
	{
		tensor output;
		tensor lastLayer_O;
		lastLayer_O = matrixTensor(weights[0], input);
		for (int i = 0; i < bias[0].size(); ++i)
		{
			lastLayer_O[i] += bias[0][i];
		}
		for (double &i : lastLayer_O) 
		{
			i = sigmoid(i);
		}

		for (int a = 1; a < weights.size() - 1; ++a) 
		{
			lastLayer_O = matrixTensor(weights[a], lastLayer_O);
			for (int i = 0; i < bias[a].size(); ++i)
			{
				lastLayer_O[i] += bias[a][i];
			}
			for (double& i : lastLayer_O)
			{
				i = sigmoid(i);
			}
		}

		
		output = matrixTensor(weights[weights.size() - 1], lastLayer_O);
		for (int i = 0; i < bias[weights.size() - 1].size(); ++i)
		{
			output[i] += bias[weights.size() - 1][i];
		}
		for (double& i : output)
		{
			i = sigmoid(i);
		}
		return output;
	}

	void train(tensor y, tensor dataset)
	{
		if (weights.empty() || bias.empty() || y.size() != bias.back().size())
		{
			return;
		}

		std::vector<tensor> activations;
		activations.reserve(weights.size() + 1);
		activations.push_back(dataset);

		tensor current = dataset;
		for (std::size_t layer = 0; layer < weights.size(); ++layer)
		{
			current = matrixTensor(weights[layer], current);
			if (bias[layer].size() != current.size())
			{
				return;
			}
			for (std::size_t i = 0; i < current.size(); ++i)
			{
				current[i] = sigmoid(current[i] + bias[layer][i]);
			}
			activations.push_back(current);
		}

		std::vector<tensor> hiddenBlames(weights.size());
		hiddenBlames.back() = Hadamard(SubtractTensors(activations.back(), y), sigmoidPrimeTensor(activations.back()));
		for (std::size_t layer = weights.size() - 1; layer > 0; --layer)
		{
			tensor propagated = matrixTensor(Transpose(weights[layer]), hiddenBlames[layer]);
			hiddenBlames[layer - 1] = Hadamard(propagated, sigmoidPrimeTensor(activations[layer]));
		}

		for (std::size_t layer = 0; layer < weights.size(); ++layer)
		{
			weights[layer] = MatrixMinusMatrix(weights[layer], scalarMatrix(learningRate, outerProduct(hiddenBlames[layer], activations[layer])));
			bias[layer] = tensorMinusTensor(bias[layer], scalarTensor(hiddenBlames[layer], learningRate));
		}
	}
};

int main() {
	

	return 0;
}

