#include <iostream>
#include <vector>
#include <algorithm>
#include <random>
#include <functional>
#include <numeric>
#include <cmath>
#include <cstdlib>
#include <numbers>
#include <fstream>
#include <string>
#include <unordered_map>

using matrix = std::vector<std::vector<double>>;
using tensor = std::vector<double>;

double sigmoid(double x) {
	return 1.0 / (1.0 + std::exp(-x));
}

matrix outerProduct(const tensor& a, const tensor& b)
{
	matrix output;
	output.resize(a.size());
	for (std::size_t i = 0; i < a.size(); ++i)
	{
		for (std::size_t j = 0; j < b.size(); ++j)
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
	for (std::size_t i = 0; i < a.size(); ++i)
	{
		output[i] = a[i] + b[i];
	}
	return output;
}

tensor TensorMinusScalar(double a, const tensor& b)
{
	tensor output;
	output.resize(b.size());
	for (std::size_t z = 0; z < b.size(); ++z)
	{
		output[z] = a - b[z];
	}
	return output;
}

tensor tensorTimesTensor(const tensor& a, const tensor& b)
{
	tensor output;
	output.resize(a.size());
	for (std::size_t i = 0; i < a.size(); ++i)
	{
		output[i] = a[i] * b[i];
	}
	return output;
}

tensor sigmoidPrimeTensor(tensor x) {
	tensor s;
	s.resize(x.size());
	for (std::size_t z = 0; z < x.size(); ++z)
	{
		s[z] = sigmoid(x[z]);
	}
	return tensorTimesTensor(s, TensorMinusScalar(1, s));
}

double random() {
	std::random_device rd;
	std::mt19937 gen(rd());
	std::uniform_int_distribution<> distr(-1, 1);
	return distr(gen);
}

double lossFunction(std::vector<double> p, std::vector<double> y)
{
	// Mean squared error
	// enter predictions in p and correct answers in y
	double summation = 0;
	for (std::size_t i = 0; i < p.size(); ++i)
	{
		summation += (y[i] - p[i]) * (y[i] - p[i]);
	}
	return summation / p.size();
}

matrix softmax(const matrix& a) 
{
	matrix output;
	output.resize(a.size());
	double summation;
	for (std::size_t i = 0; i < a.size(); ++i) 
	{
		summation = 0;
		output[i].resize(a[i].size());
		for (std::size_t j = 0; j < a[i].size(); ++j)
		{
			summation += std::exp(j);
		}
		for (std::size_t j = 0; j < a[i].size(); ++j) 
		{
			output[i][j] = std::exp(a[i][j]) / summation;
		}
		
	}
	return output;
}

tensor matrixTensor(const matrix& a, const tensor& b)
{
	tensor output(a.size(), 0);
	for (std::size_t i = 0; i < a.size(); ++i)
	{
		for (std::size_t j = 0; j < a[i].size(); ++j)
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
	for (std::size_t i = 0; i < a.size(); ++i)
	{
		for (std::size_t z = 0; z < a[i].size(); ++z)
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
	for (std::size_t z = 0; z < a.size(); ++z)
	{
		output[z] = a[z] * b[z];
	}
	return output;
}

matrix Transpose(matrix& a)
{
	matrix output;
	output.resize(a.size());
	for (std::size_t i = 0; i < a.size(); ++i)
	{
		for (std::size_t j = 0; j < a[i].size(); ++j)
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
	for (std::size_t z = 0; z < a.size(); ++z)
	{
		output[z] = a[z] - b[z];
	}
	return output;
}

matrix scalarMatrix(double a, const matrix& b)
{
	matrix output;
	output.resize(b.size());
	for (std::size_t i = 0; i < b.size(); ++i)
	{
		output[i].resize(b[i].size());
		for (std::size_t j = 0; j < b[i].size(); ++j)
		{
			output[i][j] = a * b[i][j];
		}
	}
	return output;
}

matrix MatrixMinusMatrix(const matrix& a, const matrix& b)
{
	matrix output;
	output.resize(a.size());
	for (std::size_t i = 0; i < a.size(); ++i)
	{
		for (std::size_t j = 0; j < a[i].size(); ++j)
		{
			output[i][j] = a[i][j] - b[i][j];
		}
	}
	return output;
}

matrix MatrixMultiply(const matrix& a, const matrix& b)
{
	matrix output;
	// insert logic here when you feel like it
	return output;
}

matrix MatrixSlashScalar(double a, const matrix& b) 
{
	matrix output;
	output.resize(b.size());
	for (std::size_t i = 0; i < b.size(); ++i)
	{
		output[i].resize(b[i].size());
		for (std::size_t j = 0; j < b[i].size(); ++j)
		{
			output[i][j] = b[i][j] / a;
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
		for (std::size_t i = 0; i < bias[0].size(); ++i)
		{
			lastLayer_O[i] += bias[0][i];
		}
		for (double& i : lastLayer_O)
		{
			i = sigmoid(i);
		}

		for (std::size_t a = 1; a < layer - 1; ++a)
		{
			lastLayer_O = matrixTensor(weights[a], lastLayer_O);
			for (std::size_t i = 0; i < bias[a].size(); ++i)
			{
				lastLayer_O[i] += bias[a][i];
			}
			for (double& i : lastLayer_O)
			{
				i = sigmoid(i);
			}
		}
		output = matrixTensor(weights[layer], lastLayer_O);
		for (std::size_t i = 0; i < bias[layer].size(); ++i)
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

	MLP(int l, int p, int i, double learningRate) : layerCount(l), Pcount(p), Icount(i), learningRate(learningRate){}

	MLP() : layerCount(0), Pcount(0), Icount(0), learningRate(0.1) {};

	void initialize() 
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
		for (std::size_t i = 0; i < bias[0].size(); ++i)
		{
			lastLayer_O[i] += bias[0][i];
		}
		for (double& i : lastLayer_O)
		{
			i = sigmoid(i);
		}

		for (std::size_t a = 1; a < weights.size() - 1; ++a)
		{
			lastLayer_O = matrixTensor(weights[a], lastLayer_O);
			for (std::size_t i = 0; i < bias[a].size(); ++i)
			{
				lastLayer_O[i] += bias[a][i];
			}
			for (double& i : lastLayer_O)
			{
				i = sigmoid(i);
			}
		}


		output = matrixTensor(weights[weights.size() - 1], lastLayer_O);
		for (std::size_t i = 0; i < bias[weights.size() - 1].size(); ++i)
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
		tensor yhat = activate(dataset);
		tensor finalBlame = Hadamard(SubtractTensors(yhat, y), sigmoidPrimeTensor(yhat));
		matrix hiddenBlames;
		hiddenBlames.resize(weights.size() - 1);
		hiddenBlames[hiddenBlames.size() - 1] = Hadamard(matrixTensor(Transpose(weights[weights.size() - 1]), finalBlame), sigmoidPrimeTensor(activateLayer(dataset, weights.size() - 1)));
		for (std::size_t i = static_cast<int>(hiddenBlames.size()) - 2; i >= 0; --i)
		{
			hiddenBlames[i] = Hadamard(matrixTensor(Transpose(weights[i]), hiddenBlames[i + 1]), sigmoidPrimeTensor(activateLayer(dataset, i + 1)));
		}
		matrix originalWeights;
		for (std::size_t x = 0; x < weights.size() - 1; ++x)
		{
			originalWeights = weights[x];
			weights[x] = MatrixMinusMatrix(originalWeights, scalarMatrix(learningRate, outerProduct(hiddenBlames[x], dataset)));
		}
	}
};

class AttentionHead
{
public:
	matrix QueryWeights;
	matrix KeyWeights;
	matrix ValueWeights;
	matrix Q;
	matrix K;
	matrix V;
	double dk;
	int dstart;
	int dend;
	int vocabSize;
	AttentionHead(int dModel, int vocabSize, int headCount, int headIndex) : vocabSize(vocabSize)
	{
		dk = dModel / headCount;
		dstart = headIndex * dk;
		dend = (headIndex + 1) * dk;
		QueryWeights.resize(dk);
		ValueWeights.resize(dk);
		KeyWeights.resize(dk);
	}

	matrix attention(matrix embeds) 
	{
		matrix embedSection;
		embedSection.resize(dk);
		for (int i = dstart; i < dend; ++i) 
		{
			embedSection[i] = embeds[i];
		}
		Q = MatrixMultiply(embedSection, QueryWeights);
		K = MatrixMultiply(embedSection, KeyWeights);
		V = MatrixMultiply(embedSection, ValueWeights);
		matrix attention;
		attention = MatrixMultiply(softmax(MatrixSlashScalar(dk, MatrixMultiply(Q, Transpose(K)))), V);
		return attention;
	}
};

class Block
{
private:
	void TokenizerT(const std::string& dataFileName, int vocabSize)
	{
		std::ifstream dataFile(dataFileName);
		if (!dataFile)
		{
			std::cerr << "Unable to open data file";
			return;
		}
		char character;
		int i = 0;
		while (dataFile.get(character))
		{
			tokenIDs[i] = character;
			++i;
		}
	}
public:
	int MLPPcount;
	int MLPLcount;
	double dModel;
	matrix TEV;
	// change this vector if you want subword, word, or character tokens tokens
	std::unordered_map<int, char> tokenIDs;
	double lr;
	MLP mlp;
	Block(int Pcount, int Lcount, double Dimensions, int vocabSize, double learnR) : MLPPcount(Pcount), MLPLcount(Lcount), dModel((int)Dimensions), lr(learnR)
	{
		mlp.initialize();
		TEV.resize(vocabSize);
		tokenIDs.reserve(vocabSize);
		for (tensor& i : TEV)
		{
			i.resize((int)Dimensions);
			for (double& j : i)
			{
				j = random();
			}
		}

	}
	
};

int main() {


	return 0;
}
