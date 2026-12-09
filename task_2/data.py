import random
import numpy as np
import matplotlib.pyplot as plt
import cv2
from scipy.ndimage import rotate
from sklearn.model_selection import train_test_split
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import torchvision

# Set device (use GPU if available, otherwise CPU)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


# Create plus/minus operand signs
def generate_images(number_of_images=50, sign='-'):
    blank_images = np.zeros([number_of_images, 28, 28])  # Dimensionality matches the size of MNIST images (28x28)
    x = np.random.randint(12, 16, (number_of_images, 2)) # Randomized x coordinates
    y1 = np.random.randint(6, 10, number_of_images)       # Randomized y coordinates
    y2 = np.random.randint(18, 22, number_of_images)      # Randomized y coordinates

    for i in range(number_of_images): # Generate line coordinates
        cv2.line(blank_images[i], (y1[i], x[i,0]), (y2[i], x[i, 1]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '+':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '*':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
            blank_images[i] = rotate(blank_images[i], -50, reshape=False)
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
        if sign == '/':
            cv2.line(blank_images[i], (x[i,0], y1[i]), (x[i, 1], y2[i]), (255,0,0), 2, cv2.LINE_AA)
            blank_images[i] = rotate(blank_images[i], -50, reshape=False)

    return blank_images


def to_padded_chars(integer, max_len=3, pad_right=False):
    """
    Returns a string of len()=max_len, containing the integer padded with ' ' on either right or left side
    """
    length = len(str(integer))
    padding = (max_len - length) * ' '
    if pad_right:
        return str(integer) + padding
    else:
        return padding + str(integer)

def create_data(highest_integer, num_addends=2, operands=['+', '-']):
    """
    Creates the following data for all pairs of integers up to [1:highest integer][+/-][1:highest_integer]:

    @return:
    X_text: '51+21' -> text query of an arithmetic operation (5)
    X_img : Stack of MNIST images corresponding to the query (5 x 28 x 28) -> sequence of 5 images of size 28x28
    y_text: '72 ' -> answer of the arithmetic text query
    y_img : Stack of MNIST images corresponding to the answer (3 x 28 x 28) -> sequence of 3 images of size 28x28
    """
    num_indices = [np.where(MNIST_labels == i)[0] for i in range(10)]
    num_data = [MNIST_data[inds] for inds in num_indices]
    image_mapping = dict(zip(unique_characters[:10], num_data))
    image_mapping['-'] = generate_images()
    image_mapping['+'] = generate_images(sign='+')
    image_mapping['*'] = generate_images(sign='*')
    image_mapping[' '] = np.zeros([1, 28, 28])

    X_text = []
    X_img = []
    y_text = []
    y_img = []

    for i in range(highest_integer + 1):      # First addend
        for j in range(highest_integer + 1):  # Second addend
            for sign in operands: # Create all possible combinations of operands
                query_string = to_padded_chars(str(i) + sign + str(j), max_len=max_query_length, pad_right=True)
                query_image = []
                for n, char in enumerate(query_string):
                    image_set = image_mapping[char]
                    index = np.random.randint(0, len(image_set), 1)
                    query_image.append(image_set[index].squeeze())

                result = eval(query_string)
                result_string = to_padded_chars(result, max_len=max_answer_length, pad_right=True)
                result_image = []
                for n, char in enumerate(result_string):
                    image_set = image_mapping[char]
                    index = np.random.randint(0, len(image_set), 1)
                    result_image.append(image_set[index].squeeze())

                X_text.append(query_string)
                X_img.append(np.stack(query_image))
                y_text.append(result_string)
                y_img.append(np.stack(result_image))

    return np.stack(X_text), np.stack(X_img)/255., np.stack(y_text), np.stack(y_img)/255.


# Illustrate the generated query/answer pairs

unique_characters = '0123456789+- '       # All unique characters used in the queries (13 in total: digits 0-9, operands +, -, and space ' ')
highest_integer = 99                      # Highest value of integers contained in the queries

max_int_length = len(str(highest_integer))# Maximum number of characters in an integer
max_query_length = max_int_length * 2 + 1 # Maximum length of the query string (e.g. '22+10')
max_answer_length = 3                     # Maximum length of the answer string (e.g. '-98')

# Load MNIST dataset via torchvision
mnist_train = torchvision.datasets.MNIST(root='./data', train=True, download=True)
MNIST_data = mnist_train.data.numpy()
MNIST_labels = mnist_train.targets.numpy()

# Create the data
X_text, X_img, y_text, y_img = create_data(highest_integer)
print("Data shapes:")
print(f"X_text: {X_text.shape}, X_img: {X_img.shape}, y_text: {y_text.shape}, y_img: {y_img.shape}")

## Display sample query/answer pairs
def display_sample(n):
    labels = ['X_img:', 'y_img:']
    for i, data in enumerate([X_img, y_img]):
        plt.subplot(1, 2, i + 1)
        plt.axis('off')
        plt.title(labels[i])
        plt.imshow(np.hstack(data[n]), cmap='gray')
    print('='*50, f'\nQuery #{n}\n\nX_text: "{X_text[n]}" = y_text: "{y_text[n]}"')
    plt.show()

for _ in range(3):
    display_sample(np.random.randint(0, len(X_text)))


# One-hot encoding/decoding the text queries/answers so that they can be processed using RNNs

def encode_labels(labels, max_len=3):
    n = len(labels)
    length = len(labels[0])
    char_map = dict(zip(unique_characters, range(len(unique_characters))))
    one_hot = np.zeros([n, length, len(unique_characters)], dtype=np.float32)
    for i, label in enumerate(labels):
        for j, char in enumerate(label):
            one_hot[i, j, char_map[char]] = 1.0
    return torch.tensor(one_hot, dtype=torch.float32)

def decode_labels(logits_or_onehot):
    if isinstance(logits_or_onehot, torch.Tensor):
        pred = torch.argmax(logits_or_onehot, dim=2).cpu().numpy()
    else:
        pred = np.argmax(logits_or_onehot, axis=2)
    predicted = [''.join([unique_characters[i] for i in seq]) for seq in pred]
    return predicted

X_text_onehot = encode_labels(X_text)
y_text_onehot = encode_labels(y_text)

print(f"X_text_onehot shape: {X_text_onehot.shape}, y_text_onehot shape: {y_text_onehot.shape}")
