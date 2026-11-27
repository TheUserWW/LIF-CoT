"""Explicitly download/cache GPT-2 artifacts before offline training."""
import argparse

from transformers import AutoTokenizer, GPT2LMHeadModel


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='gpt2')
    parser.add_argument('--tokenizer-only', action='store_true')
    parser.add_argument('--offline', action='store_true')
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=args.offline)
    print(f'Tokenizer ready: {args.model}, vocabulary={len(tokenizer)}')
    if not args.tokenizer_only:
        model = GPT2LMHeadModel.from_pretrained(args.model, local_files_only=args.offline)
        print(f'Backbone ready: parameters={sum(p.numel() for p in model.parameters())}')


if __name__ == '__main__':
    main()
