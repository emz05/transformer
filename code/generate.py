import torch
from datasets import load_dataset
from tqdm import tqdm

from model import GPT, GPTConfig
from tokenizer import build_tokenizer

from torch.nn import functional as F


def load_model(model_path, config):
    model = GPT(config)
    checkpoint = torch.load(model_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    model.eval()
    return model


def sample_from_logits(logits, temp=1.0):
    # logits = top_k_logits(logits, top_k)
    probabilities = F.softmax(logits / temp, dim=-1)
    next_token = torch.multinomial(probabilities, 1, replacement=True)
    return next_token


def generate_sample(model, tokenizer, conditions, max_length):
    model.eval()
    input_ids = tokenizer.generation_encode(conditions)
    input_ids = torch.tensor([input_ids], dtype=torch.long)
    len_conditions = len(input_ids[0])

    with torch.no_grad():
        for step in range(max_length - len_conditions):
            print(f"[gen] step={step} len={input_ids.shape[1]}", flush=True)

            words = model(input_ids)
            logits = words[0]
            current = logits[:, -1, :]

            next_token = sample_from_logits(current, temp=1)
            print(f"[gen] token={next_token.item()} word={tokenizer.reverse_vocab.get(next_token.item(), '?')}", flush=True)

            input_ids = torch.cat([input_ids, next_token], dim=1)

            if next_token.item() in (tokenizer.vocab['</s>'], tokenizer.vocab['<pad>']):
                print("[gen] hit eos/pad, breaking", flush=True)
                break

        text_tensor = input_ids[0][len_conditions:]
        print(f"[gen] generated len={text_tensor.numel()}", flush=True)
        if text_tensor.numel() == 0:
            return ""
        generated_text = tokenizer.decode(text_tensor)
        print(f"[gen] result='{generated_text}'", flush=True)
        return generated_text



def generate(args):

    data_SCAN = load_dataset("scan", args.data_split)

    max_len = args.max_len
    tokenizer, vocab_size = build_tokenizer(args, data_SCAN, max_len, args.output_tokenizer_dir)

    mconf = GPTConfig(vocab_size, max_len,
                      n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd,
                      isconditional=True)

    # Load model and tokenizer
    print("loading model")
    model = load_model(args.ckpt_path, mconf)
    print('total params:', sum(p.numel() for p in model.parameters()))


    # Sample generation
    test_data = data_SCAN['test']
    correct_count = 0
    pbar = tqdm(enumerate(test_data), total=len(test_data))
    for i, data in pbar:
        generated_actions = generate_sample(model, tokenizer, data['commands'], max_len)
        if generated_actions == data['actions']:
            correct_count += 1
        pbar.set_description(f'Accuracy: {correct_count / (i + 1):.4f}')
    print(f'Test accuracy: {correct_count / len(test_data)}')
