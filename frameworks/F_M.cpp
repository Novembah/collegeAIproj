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



class MLP
{
public:
	std::vector<matrix> weights;
	matrix bias;

	MLP() 
	{
		for (matrix i : weights) 
		{
			for (std::vector<double> j : i) 
			{
				for (double x : j)
				{
					x = random();
				}
			}
		}
		for (tensor i : bias) 
		{
			for (double j : i) 
			{
				j = random();
			}
		}
	}

	tensor activate(tensor input) 
	{
		tensor output;
		tensor lastLayer_O;
		for (int i = 0; i < weights[0].size(); ++i)
		{
			lastLayer_O = matrixTensor(weights[0], input);
		}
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
			for (int i = 0; i < weights[a].size(); ++i)
			{
				lastLayer_O = matrixTensor(weights[a], lastLayer_O);
			}
			for (int i = 0; i < bias[a].size(); ++i)
			{
				lastLayer_O[i] += bias[a][i];
			}
			for (double& i : lastLayer_O)
			{
				i = sigmoid(i);
			}
		}

		for (int i = 0; i < weights[weights.size() - 1].size(); ++i)
		{
			output = matrixTensor(weights[weights.size() - 1], input);
		}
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
};

int main() {
	return 0;
}

