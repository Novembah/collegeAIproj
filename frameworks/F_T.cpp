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

matrix sinusoidalEncoding(std::size_t sequenceLength, std::size_t dimensions)
{
	matrix output(sequenceLength, tensor(dimensions, 0.0));
	for (std::size_t position = 0; position < sequenceLength; ++position)
	{
		for (std::size_t i = 0; i < dimensions; ++i)
		{
			const double exponent = static_cast<double>(2 * (i / 2)) / static_cast<double>(dimensions);
			const double angle = static_cast<double>(position) / std::pow(10000.0, exponent);
			output[position][i] = (i % 2 == 0) ? std::sin(angle) : std::cos(angle);
		}
	}
	return output;
}

double sigmoid(double x) {
	if (x >= 0.0)
	{
		const double exponent = std::exp(-x);
		return 1.0 / (1.0 + exponent);
	}
	const double exponent = std::exp(x);
	return exponent / (1.0 + exponent);
}

matrix outerProduct(const tensor& a, const tensor& b)
{
	matrix output(a.size(), tensor(b.size(), 0.0));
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
	tensor output(std::min(a.size(), b.size()), 0.0);
	for (std::size_t i = 0; i < output.size(); ++i)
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
	tensor output(std::min(a.size(), b.size()), 0.0);
	for (std::size_t i = 0; i < output.size(); ++i)
	{
		output[i] = a[i] * b[i];
	}
	return output;
}

tensor sigmoidPrimeTensor(const tensor& activated) {
	tensor derivative;
	derivative.resize(activated.size());
	for (std::size_t z = 0; z < activated.size(); ++z)
	{
		derivative[z] = activated[z] * (1.0 - activated[z]);
	}
	return derivative;
}

double random() {
	static std::random_device rd;
	static std::mt19937 gen(rd());
	static std::uniform_real_distribution<double> distr(-1.0, 1.0);
	return distr(gen);
}

double lossFunction(const std::vector<double>& p, const std::vector<double>& y)
{
	if (p.empty() || p.size() != y.size())
	{
		return 0.0;
	}
	double summation = 0.0;
	for (std::size_t i = 0; i < p.size(); ++i)
	{
		const double difference = y[i] - p[i];
		summation += difference * difference;
	}
	return summation / static_cast<double>(p.size());
}

matrix softmax(const matrix& a)
{
	matrix output(a.size());
	for (std::size_t i = 0; i < a.size(); ++i)
	{
		if (a[i].empty())
		{
			continue;
		}

		const double maximum = *std::max_element(a[i].begin(), a[i].end());
		double summation = 0.0;
		output[i].resize(a[i].size());
		for (std::size_t j = 0; j < a[i].size(); ++j)
		{
			output[i][j] = std::exp(a[i][j] - maximum);
			summation += output[i][j];
		}
		for (std::size_t j = 0; j < a[i].size(); ++j)
		{
			output[i][j] /= summation;
		}
	}
	return output;
}

tensor matrixTensor(const matrix& a, const tensor& b)
{
	tensor output(a.size(), 0.0);
	for (std::size_t i = 0; i < a.size(); ++i)
	{
		const std::size_t columns = std::min(a[i].size(), b.size());
		for (std::size_t j = 0; j < columns; ++j)
		{
			output[i] += a[i][j] * b[j];
		}
	}
	return output;
}

matrix Hadamard(const matrix& a, const matrix& b)
{
	matrix output(a.size(), tensor(0));
	for (std::size_t i = 0; i < a.size(); ++i)
	{
		output[i].resize(a[i].size());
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

matrix Transpose(const matrix& a)
{
	if (a.empty())
	{
		return {};
	}

	matrix output(a.front().size(), tensor(a.size(), 0.0));
	for (std::size_t i = 0; i < a.size(); ++i)
	{
		for (std::size_t j = 0; j < a[i].size(); ++j)
		{
			output[j][i] = a[i][j];
		}
	}
	return output;
}

tensor SubtractTensors(const tensor& a, const tensor& b)
{
	tensor output(std::min(a.size(), b.size()), 0.0);
	for (std::size_t z = 0; z < output.size(); ++z)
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
	matrix output(std::min(a.size(), b.size()));
	for (std::size_t i = 0; i < output.size(); ++i)
	{
		output[i].resize(std::min(a[i].size(), b[i].size()));
		for (std::size_t j = 0; j < output[i].size(); ++j)
		{
			output[i][j] = a[i][j] - b[i][j];
		}
	}
	return output;
}

double averageTensor(const tensor& a) 
{
	double sum = std::accumulate(a.begin(), a.end(), 0.0);
	double average = sum / a.size();
	return average;

}

tensor tensorMinusTensor(const tensor& a, const tensor& b)
{
	tensor output(std::min(a.size(), b.size()), 0.0);
	for (std::size_t z = 0; z < output.size(); ++z)
	{
		output[z] = a[z] - b[z];
	}
	return output;
}

tensor scalarTensor(const tensor& a, double b) 
{
	tensor output;
	output.resize(a.size());
	for (std::size_t z = 0; z < a.size(); ++z)
	{
		output[z] = a[z] * b;
	}
	return output;
}

matrix MatrixMultiply(const matrix& a, const matrix& b)
{
	if (a.empty() || b.empty())
	{
		return {};
	}

	matrix output(a.size(), tensor(b.front().size(), 0.0));
	for (std::size_t i = 0; i < a.size(); ++i)
	{
		for (std::size_t j = 0; j < b.front().size(); ++j)
		{
			double sum = 0.0;
			for (std::size_t x = 0; x < a[i].size() && x < b.size(); ++x)
			{
				if (j < b[x].size())
				{
					sum += a[i][x] * b[x][j];
				}
			}
			output[i][j] = sum;
		}
	}
	return output;
}

matrix Concatenate(const matrix& a, const matrix& b)
{
	matrix output = a;
	for (std::size_t i = 0; i < std::min(a.size(), b.size()); ++i)
	{
		output[i].insert(output[i].end(), b[i].begin(), b[i].end());
	}
	return output;
}

matrix MatrixSlashScalar(double a, const matrix& b)
{
	matrix output(b.size());
	if (a == 0.0)
	{
		return b;
	}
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

int findKey(char targetChar, const std::unordered_map<int, char>& map)
{
	for (const auto& [key, val] : map)
	{
		if (val == targetChar)
		{
			return key;
		}
	}
	return -1;
}

class MLP
{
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
		for (std::size_t layer = 0; layer < weights.size(); ++layer)
		{
			const std::size_t inputSize = (layer == 0) ? static_cast<std::size_t>(Icount) : static_cast<std::size_t>(Pcount);
			weights[layer].resize(static_cast<std::size_t>(Pcount), tensor(inputSize, 0.0));
			for (tensor& row : weights[layer])
			{
				for (double& value : row)
				{
					value = random();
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

	tensor activate(const tensor& input)
	{
		if (weights.empty() || bias.empty())
		{
			return input;
		}

		tensor current = input;
		for (std::size_t layer = 0; layer < weights.size(); ++layer)
		{
			current = matrixTensor(weights[layer], current);
			if (bias[layer].size() != current.size())
			{
				return {};
			}
			for (std::size_t i = 0; i < current.size(); ++i)
			{
				current[i] = sigmoid(current[i] + bias[layer][i]);
			}
		}
		return current;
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

class AttentionHead
{
public:
	matrix QueryWeights;
	matrix KeyWeights;
	matrix ValueWeights;
	matrix Q;
	matrix K;
	matrix V;
	int dk;
	int dstart;
	int dend;
	int vocabSize;
	AttentionHead(int dModel, int vocabSize, int headCount, int headIndex) : vocabSize(vocabSize)
	{
		dk = (headCount > 0) ? dModel / headCount : dModel;
		dstart = (headCount > 0) ? headIndex * dk : 0;
		dend = (headCount > 0) ? (headIndex + 1) * dk : dModel;
		QueryWeights.resize(dk, tensor(dk, 0.0));
		ValueWeights.resize(dk, tensor(dk, 0.0));
		KeyWeights.resize(dk, tensor(dk, 0.0));
		for (matrix* weights : { &QueryWeights, &KeyWeights, &ValueWeights })
		{
			for (tensor& row : *weights)
			{
				for (double& value : row)
				{
					value = random();
				}
			}
		}
	}

	matrix attention(const matrix& embeds)
	{
		matrix embedSection;
		embedSection.reserve(static_cast<std::size_t>(embeds.size()));
		for (const tensor& embedding : embeds)
		{
			if (static_cast<std::size_t>(dend) <= embedding.size())
			{
				embedSection.emplace_back(embedding.begin() + dstart, embedding.begin() + dend);
			}
		}
		if (embedSection.empty() || static_cast<int>(dk) <= 0)
		{
			return {};
		}

		Q = MatrixMultiply(embedSection, QueryWeights);
		K = MatrixMultiply(embedSection, KeyWeights);
		V = MatrixMultiply(embedSection, ValueWeights);
		matrix scaled = MatrixSlashScalar(std::sqrt(static_cast<double>(dk)), MatrixMultiply(Q, Transpose(K)));
		return MatrixMultiply(softmax(scaled), V);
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
			std::cerr << "Unable to open data file\n";
			return;
		}
		char character;
		int i = 0;
		while (dataFile.get(character) && i < vocabSize)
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
	std::vector<AttentionHead> MHA;
	// change this vector if you want subword, word, or character tokens tokens
	std::unordered_map<int, char> tokenIDs;
	double lr;
	MLP mlp;
	Block(int Pcount, int Lcount, double Dimensions, int vocabSize, double learnR)
		: MLPPcount(Pcount), MLPLcount(Lcount), dModel(static_cast<int>(Dimensions)), lr(learnR),
		mlp(Lcount, Pcount, static_cast<int>(Dimensions), learnR)
	{
		mlp.initialize();
		TokenizerT("Charset.txt", vocabSize);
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
	
	tensor activate(const std::string& input, int blockCount)
	{
		matrix tokens;
		tensor output;
		tokens.resize(input.length());
		for (int i = 0; i < tokens.size(); ++i)
		{
			tokens[i].resize(dModel);
			int tokenID = findKey(input[i], tokenIDs);
			for (std::size_t j = 0; j < tokens[i].size(); ++j)
			{
				tokens[i][j] = TEV[tokenID][j];
			}
		}
		for (std::size_t x = 0; x <= blockCount; ++x)
		{
			matrix mlpOutput;
			for (std::size_t i = 0; i < tokens.size(); ++i)
			{
				mlpOutput[i] = mlp.activate(tokens[i]);
			}
			for (std::size_t i = 0; i < MHA.size(); ++i)
			{
				MHA[i].attention(mlpOutput);
			}
		}
		
	}
};

int main() {


	return 0;
}
