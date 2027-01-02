# roman-urdu

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-blue) ![License: MIT](https://img.shields.io/badge/license-MIT-green)

Millions of people type Urdu in English letters, and there is no agreed spelling. One customer writes
"shikayat" (complaint), the next "shikaayat", a third writes شکایت. A shop or a helpline that searches
its messages for one of them misses the others. This tool writes such messages in Urdu script, and
finds a word however it was spelled, in either script.

```
$ romanurdu read "Assalam o alaikum, mera order abhi tak nahi aya. Kab tak milega?"
السلام علیکم، میرا آرڈر ابھی تک نہیں آیا۔ کب تک ملےگا؟

$ romanurdu find shikayat examples/messages.txt
1: Bijli ka bill bohat zyada aya hai, meri shikayat darj karein  [shikayat 1.00]
3: 3 din pehle shikaayat ki thi, abhi tak koi jawab nahi  [shikaayat 0.96]
5: بجلی تین دن سے بند ہے، میری شکایت لکھ لیں  [شکایت 0.94]
3 of 10 messages
```

The words next to a word help to read it. In the next message "kha" is first "said" and then "ate":

```
$ romanurdu read "ap ne kha k khana kha lia"
آپ نے کہا کہ کھانا کھا لیا
```

It also makes mistakes. The file has a fourth complaint, spelled "shikyat", and the search misses it.
Ask for more than one reading to see where it is unsure:

```
$ romanurdu read "mera bhai kal subah aya tha" --top 3
mera   میرا 93%  میر 2%  مرا 1%
bhai   بھائی 77%  بھی 23%  بہائی <1%
kal    کل 82%  کا 9%  کال 3%
subah  صوبہ 56%  صبح 41%  سبا <1%
aya    آیا 74%  ایا 6%  و 5%
tha    تھا 94%  تا 2%  تہ <1%
```

"subah" (morning) came out as "province". What it knows about words and their neighbours comes from
Wikipedia, which writes about provinces more than about mornings.

## Results

### Whole sentences

4,880 Wikipedia sentences that people typed in Roman letters, 85,735 words. Word error rate counts
wrong, missing and extra words, so lower is better.

| | Word error rate |
| --- | --- |
| Look up the nearest known spelling | 60.9% |
| Letter table | 55.0% |
| Letter table, then the closest word in the word list | 49.6% |
| Chunk model | 29.6% |
| Chunk model + word list | 15.8% |
| **Chunk model + word list + the words next to it** | **13.0%** |

- **The words next to it take away more than one mistake in six.** This is what `read` does with a
  message. The other rows read every word on its own.
- **The confidence means something here.** It is at least 80% sure of 83% of the words and right on
  95.0% of those. On the rest it is right 61.8% of the time. This and the next point were counted
  word by word, on the 3,574 sentences where the number of words comes out the same.
- **A word that is new to both the pairs and the word list is mostly wrong.** That is 1% of the words
  here. The word list makes them worse, 11.7% right instead of 23.1%, because it pulls a rare name
  towards a common word. The neighbours change little, 11.9%.
- **Some sentences are not new to the word list.** The words of 715 of them occur in the same order
  in the text that the list and the neighbours are counted on. More than half of those have one to
  three words. Without them the error rate is 12.9%.
- **The tested model never saw the commonest words.** The makers of the word pairs took every spelling
  in their test sets out of training, and with them "hai", "ke" and "aur". The nearest-spelling lookup
  got them back, because without them it has no chance.

### Single words never seen in training

14,423 Roman spellings of Urdu words that are not in the training pairs. A lookup can only give back
words it has met, so it gets none of these.

| | First answer | In the first five | Wrong letters |
| --- | --- | --- | --- |
| Nearest known spelling | 0% | 0% | 40.8% |
| Letter table | 17.0% | 17.0% | 31.2% |
| Letter table, then the closest word in the word list | 23.5% | 23.5% | 38.1% |
| **Chunk model** | **42.2%** | **72.6%** | **17.4%** |
| Chunk model + word list | 56.1% | 81.7% | 14.2% |

- **Read the last row with care.** Most of these test words were picked from the same Wikipedia text
  that the word list is counted on, and 77% of the test rows are in the list. So the row above it is
  the fair one for a new word. The sentences are the better test of the list, because they come from
  other articles.
- **"Never seen" needed a check.** As written, no test word is in training. With Arabic and Urdu forms
  of one letter treated as the same, 116 of 6,321 are, and they are left out above. With them the
  first answer is right 42.3% of the time, so they hardly matter.
- **Stuck-together words matter more.** Many training pairs were cut from web text by a program and
  hold two words in one. Of the 14,423 rows, 8,965 have a word that sits inside a longer training
  word. On the other 5,458 the chunk model gets 35.9% first and 62.9% in five. Those are harder in
  any case: the letter table drops from 17.0% to 6.1%.
- **It is a little too sure of single words.** With the word list it is at least 80% sure of 28% of
  them. It says 91% on average there and is right on 80.7%.
- **A published neural model is ahead on three of the four sources.** The table has the figures from
  [the paper behind the word pairs](https://arxiv.org/abs/2205.03018), whose model learned from 21
  languages. An older system gets 36.7% on the Dakshina words. Here the answers of this tool are
  compared with the file as written, so an Arabic letter form in the test word counts as an error. The
  comparison is still rough: the paper lists 1,209 Indian names and the public file has 1,174.
- **With a word list on both sides** the paper's model gets 47.0% on the Dakshina words and this tool
  54.6%, but the list used here has the head start described above.

| First answer right, no word list | Rows | Chunk model | Paper's model |
| --- | --- | --- | --- |
| Dakshina, words from Wikipedia | 10,451 | 37.7% | 42.1% |
| AK-Uni, words with unusual letter runs | 2,437 | 54.1% | 48.4% |
| AK-NEI, Indian names | 1,174 | 38.5% | 47.7% |
| AK-NEF, foreign names | 816 | 35.9% | 48.0% |

### What goes wrong

Share of the chunk model's wrong first answers on new words:

| Kind | Share | Example (written, should be) |
| --- | --- | --- |
| A vowel letter left out, added or changed | 39.0% | ودھن, ودھان |
| Another letter with the same sound, such as ز ذ ض ظ | 10.6% | ونہو, ونحو |
| Hard for soft t, d or r, or the reverse | 4.5% | نٹیا, نتیا |
| Final "a" written ہ for ا, or the reverse | 2.3% | کتہ, کتا |
| Final nasal n left out or added | 0.6% | انسانو, انسانوں |
| More than one of the first three | 19.6% | مقول, معقول |
| Anything else | 23.5% | غزیں, گزیں |

Most of these are things Roman spelling does not show. It has one "t" for ت and ٹ, and one "z" for
four Urdu letters.

### Search

11,214 searches, each with one spelling of a word, in a pile of 14,612 different spellings from the test
words. The goal is to get back the other spellings and nothing else.

| | Other spellings found | Wrong words per search | Right among returned |
| --- | --- | --- | --- |
| Exact match | 0% | 0 | none returned |
| Edit distance | 48.2% | 1.44 | 53.4% |
| **By sound** | **78.1%** | **0.70** | **80.5%** |

| Across scripts | Found | Wrong words per search |
| --- | --- | --- |
| Roman search, Urdu text | 78.2% | 0.11 |
| Urdu search, Roman text | 77.7% | 0.26 |

Exact match across scripts finds nothing. With the letter table in between it finds 17.2% and 15.1%.
Expect more wrong words from a larger pile. `--similar` moves the balance.

## Usage

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

romanurdu download                   # 44 MB, checksums verified
romanurdu train                      # about two minutes, no GPU
romanurdu read "zindagi bohat khubsurat hai"
romanurdu read - --json < message.txt
romanurdu find shikayat messages.txt --similar 0.05
romanurdu find "bijli bill" messages.txt    # messages with both words, in any order
pytest                               # a short word list, no download
```

To repeat the results:

```bash
romanurdu train --for-test           # leaves the validation and test words out
romanurdu evaluate sentences         # each part takes three to six minutes
romanurdu evaluate words
romanurdu evaluate search
romanurdu tune letters               # also: list, context, search. Reads no test data
```

The numbers are in [`reports/scores.json`](reports/scores.json) and the settings that were tried in
[`reports/tuning.json`](reports/tuning.json). Times are from a laptop with an Intel Core i5-4300M.
After training nothing needs a network, and no message leaves your computer.

## How it works

| Module | Responsibility |
| --- | --- |
| `data.py` | Download, verify and load pairs, sentences and word counts |
| `clean.py` | One form for every word: Arabic letter forms, vowel marks, stretched letters |
| `align.py` | Learn from word pairs which letters stand for which (EM) |
| `ngram.py` | Chances of a letter chunk after the four before it (Kneser-Ney) |
| `model.py` | Beam search over every way to cut a word into chunks |
| `reader.py` | Weigh in how common each word is, read whole messages, save and load |
| `context.py` | Weigh in how often two words stand next to each other |
| `search.py` | Compare words by what they may say |
| `baselines.py`, `evaluate.py`, `testing.py`, `tuning.py` | The simple alternatives, the scores and the settings |

- **Chunks, not letters.** Nobody told the model that "sh" is ش or that "z" can be ز, ذ, ض or ظ. It
  finds that by cutting 76,000 typed pairs into chunks of one to three Roman letters and up to two Urdu
  letters, again and again, until the cuts explain the pairs best.
- **Neighbours are counted, not learned.** Of the word pairs in the Wikipedia text, the 548,000 that
  occur more than once are kept. For every word the chances of all readings of the whole sentence are
  added up (forward-backward). A number counts as a word, so "2 din" is "2 days" and not "2 religion".
- **Greetings come from a short list.** "Assalam o alaikum", "asalam-o-alikum", "inshallah" and a few
  more set phrases have one way to be written in Urdu script, so their letters are not read one by
  one. The sentences above were scored without this.
- **Abbreviations are written by the names of their letters,** as people say them: "CNIC" becomes
  سی این آئی سی. That holds for words in capitals without a vowel and for a list of common ones with
  one, such as "FIR". Any other word in capitals may be somebody raising their voice, so it is read.
  So are the words that chats shorten, such as "BHT" for "bohat".
  The sentences above were scored without this too.
- **Search compares readings, not spellings.** Every word becomes its likely Urdu readings with their
  chances. Letters that sound the same count as one. Two words match when their readings overlap,
  which is also why it works across scripts.
- **A saved model is plain arrays,** so opening one never runs code from it.

## Limits

- Tested on Wikipedia sentences typed by annotators. Real chats have more slang, more English and
  more shortcuts such as "plz" or "h" for "hai". That was not measured, and the messages on this page
  are invented.
- Only the words right next to each other help, and only as Wikipedia uses them. Chats talk about
  other things, in other words.
- What is not an Urdu word is meant to stay as it was typed: links, "Rs. 500", "5 pm", "B-12". It has
  to look like one of those, so "2mro" is read as if it were Urdu.
- Neat spacing is not restored. "milega" comes out as ملےگا, where many would write ملے گا.
- Search finds words, not meanings: "shikayat" does not find "complaint".

## Data

- Word pairs: [Aksharantar](https://huggingface.co/datasets/ai4bharat/Aksharantar) by Yash Madhani,
  Sushane Parthan, Priyanka Bedekar and others at AI4Bharat. The card gives CC BY for the pairs
  collected by hand and CC0 for the mined ones and those from existing sources. The largest typed
  part comes from Dakshina, whose own licence is CC BY-SA 4.0.
- Sentences and the text for the word counts: [Dakshina](https://github.com/google-research-datasets/dakshina)
  by Brian Roark and others at Google Research, CC BY-SA 4.0, from Wikipedia. `download` fetches the
  26 MB it needs out of a 2 GB archive.

The data is not part of this repo.

## License

MIT
