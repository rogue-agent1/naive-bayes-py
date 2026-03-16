#!/usr/bin/env python3
"""Naive Bayes text classifier."""
import re,math,argparse,json,collections
class NaiveBayes:
    def __init__(s): s.class_counts=collections.Counter();s.word_counts=collections.defaultdict(collections.Counter);s.vocab=set()
    def train(s,text,label):
        words=re.findall(r'\b\w+\b',text.lower());s.class_counts[label]+=1
        for w in words: s.word_counts[label][w]+=1;s.vocab.add(w)
    def predict(s,text):
        words=re.findall(r'\b\w+\b',text.lower());total=sum(s.class_counts.values());scores={}
        for label in s.class_counts:
            score=math.log(s.class_counts[label]/total)
            total_words=sum(s.word_counts[label].values())
            for w in words:
                score+=math.log((s.word_counts[label][w]+1)/(total_words+len(s.vocab)))
            scores[label]=score
        return max(scores,key=scores.get),scores
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="cmd")
    a=sub.add_parser("train");a.add_argument("file")
    a=sub.add_parser("demo")
    args=p.parse_args()
    if args.cmd=="demo":
        nb=NaiveBayes()
        for text,label in[("great movie loved it","pos"),("terrible waste of time","neg"),("amazing performance","pos"),("awful boring film","neg"),("wonderful acting brilliant","pos"),("horrible plot bad","neg")]:
            nb.train(text,label)
        tests=["great film amazing","terrible movie boring","loved the performance"]
        for t in tests:
            label,scores=nb.predict(t)
            print(f"  '{t}' → {label} ({', '.join(f'{k}:{v:.2f}' for k,v in scores.items())})")
if __name__=="__main__": main()
