import torch

if torch.cuda.is_available():
    device = torch.device('cuda')
elif torch.backends.mps.is_available():
    device = torch.device('mps')
else:
    device = torch.device('cpu')

DATA_DIR = '../data'
SAMPLE_SIZE = 50
BATCH_SIZE = 8

ALL_AAS = 'ACDEFGHIKLMNPQRSTUVWXY'
SPECIAL_TOKENS = {'<PAD>': 0, '<UNK>': 1}
AA_TO_IDX = {aa: i + len(SPECIAL_TOKENS) for i, aa in enumerate(ALL_AAS)}
VOCAB_SIZE = len(SPECIAL_TOKENS) + len(ALL_AAS)
PAD_IDX = SPECIAL_TOKENS['<PAD>']
UNK_IDX = SPECIAL_TOKENS['<UNK>']

NUM_CLASSES = 3
LABEL_PAD = -1
