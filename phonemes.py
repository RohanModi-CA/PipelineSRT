# phonemes.py

import librosa
import torch
import torchaudio.functional
from transformers import Wav2Vec2Processor, Wav2Vec2ForCTC
import re

import warnings
# We are on 2.8 and will not use 2.9 or later.
deprecation_message = "torchaudio.functional._alignment.forced_align has been deprecated"
warnings.filterwarnings('ignore', message=deprecation_message)


"""
The goal of phonemes.py is to create two main functions:

1.) a function that takes in an audio file and outputs the argmax'ed string. Also returns any
    computational results useful for step 2, to avoid repeating it.

2.) A function that takes the computation results, some text, and forced aligns it, returning a list of 
list of wts dictionaries.
"""

def _filter_tokens(tokens:list[str])->list[str]:
    out:list[str] = []
    
    out = [token for token in tokens if token not in ['<pad>']]
    out = [token if token != '|' else ' ' for token in out]

    new_out:list[str] = []
    # Filter out repeats
    for i, _ in enumerate(out):
        if i==0 or out[i] != out[i-1]:
            new_out.append(out[i])

    out = new_out

    return out

def _tokens_to_final_str(tokens:list[str])->str:
    inp = _filter_tokens(tokens)
    
    out = "".join(inp)
    return out

def _preprocess_alignment_text(text_for_align:str, processor:Wav2Vec2Processor)->str:
    # First, let's get the vocabulary of the model.
    vocab_dict:dict = processor.tokenizer.get_vocab()
    vocab_list:list = list(vocab_dict.keys())

    cleaned_vocab_list:list = [char for char in vocab_list if len(str(char))==1]
    cleaned_vocab_str:str = "".join(cleaned_vocab_list)

    # If all lowercase or all uppercase, make the alignment text that way as well.
    if cleaned_vocab_str.lower() == cleaned_vocab_str:
        text_for_align = text_for_align.lower()
    elif cleaned_vocab_str.upper() == cleaned_vocab_str:
        text_for_align = text_for_align.upper()

    # We will assume that the model uses a PIPE '|' character for spaces, since this is apparently common.
    assert('|' in cleaned_vocab_list)

    text_for_align = text_for_align.replace(' ', '|')
    repattern = "[^" + re.escape(cleaned_vocab_str) + "]"
    text_for_align = re.sub(repattern, '', text_for_align)

    return text_for_align


def _center_wts_spaces(inp_wts:list[dict])->list[dict]:
    """
    This will just put the spaces at the middle of the words.
    """

    out_wts:list[dict] = []
    
    len_inp_wts = len(inp_wts)

    for i, _ in enumerate(inp_wts):
        wts_i:dict = inp_wts[i]

        if i!=0:
            stop = wts_i['timestamps'][1]
            start =  (1/2) * (inp_wts[i-1]['timestamps'][1] + inp_wts[i]['timestamps'][0])

            wts_i['timestamps'] = (start, stop)
        
        if i != len_inp_wts - 1:
            start = wts_i['timestamps'][0]
            stop = (1/2) * (inp_wts[i]['timestamps'][1] + inp_wts[i+1]['timestamps'][0])
            
            wts_i['timestamps'] = (start, stop)

        out_wts.append(wts_i)
    return out_wts


def _token_spans_to_wts(token_spans:list, audio_duration:float, emissions_shape_0: float, processor: Wav2Vec2Processor)->list[dict]:
    wts:list[dict] = []

    frame_len:float = audio_duration / emissions_shape_0

    total_current_word_score:float = 0.0
    total_current_word_length:int = 0.0
    current_word_str:str = "" 
    current_word_start:float = 0.0
    current_word_end:float = 0.0

    token_spans_len = len(token_spans)
    for i, span in enumerate(token_spans):
        start_sec = span.start * frame_len
        end_sec = span.end * frame_len
        token_id = span.token

        # This is not in log: merge_tokens unlogged it.
        confidence = span.score

        # Get the corresponding char. This must be one char long due to our text preprocessing.
        char:str = processor.tokenizer.convert_ids_to_tokens([token_id])[0]

        if char != '|':
            total_current_word_length += 1
            total_current_word_score += confidence
            current_word_end = end_sec
            current_word_str += char

        if char=='|' or i==token_spans_len-1:
            if total_current_word_length != 0:
                char = ' '
                word_score:float = total_current_word_score / total_current_word_length
                dict_entry:dict = {'word': current_word_str, 'timestamps': (current_word_start, current_word_end), 'score': word_score}
                wts.append(dict_entry)

            current_word_str = ""
            current_word_start = start_sec
            total_current_word_score = 0
            total_current_word_length = 0



    return _center_wts_spaces(wts)


def audio_to_string(filepath:str, model_name:str)->tuple[str, torch.Tensor, int]:
    """
    Returns an argmax'ed string. Returns logits, as well as the duration of the clip in seconds,
    which is later on.
    """

    # First we need to load the processor and model.
    # The processor converts the audio to tensors, 
    # and the model works purely on tensors.

    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name)

    # Specify we are at inference, not training.
    model.eval()

    # Get the amplitude time-series
    timeseries, sr = librosa.load(filepath, sr=16000)

    # Preprocessed waveform data
    inputs = processor(timeseries, sampling_rate=sr, return_tensors="pt", padding=True)

    with torch.no_grad():
        # Actual output of the model, the probabilities
        logits = model(inputs.input_values).logits

    # Now we take the ids of characters with the highest probabilities.
    # Probabilities are in the last dimension.
    predicted_ids = torch.argmax(logits, dim=-1)


    # id-> characters
    tokens = processor.tokenizer.convert_ids_to_tokens(predicted_ids[0].tolist())

    final_str:str = _tokens_to_final_str(tokens)

    return final_str, logits, timeseries.shape[0]/sr


def forced_align(text_for_align:str, model_name:str, logits:torch.Tensor, timeseries_shape:int)->list[dict]:
    """
    This function will take the data from the previous step,
    as well as the text to align to, and it will return the forced aligned WTS.
    """

    # Load in the models.
    processor = Wav2Vec2Processor.from_pretrained(model_name)
    model = Wav2Vec2ForCTC.from_pretrained(model_name)
    model.eval()

    # So now we'll normalize the text.
    text_for_align = _preprocess_alignment_text(text_for_align, processor)

    
    # We'll begin the forced alignment. First we need to get log-probabilities from logits.
    emissions = torch.softmax(logits, dim=-1)
    emissions[0].cpu().detach() # Take first entry of the batch

    # Tokenize the alignment text
    target_ids = processor.tokenizer(text_for_align).input_ids

    # Now we just try to find the most likely path that leads to this.
    # The <pad> character should generally be the zero.
    # This gives us the per-frame aligned:
    aligned_tokens, scores = torchaudio.functional.forced_align(emissions, torch.tensor([target_ids]), blank=0)
    
    # Now we merge per-frames to get spans of repeated characters
    token_spans = torchaudio.functional.merge_tokens(aligned_tokens[0], scores[0])
    

    wts = _token_spans_to_wts(token_spans, duration, emissions.shape[0], processor)

    return wts



### TEST ###
r"""
model_name = "jonatasgrosman/wav2vec2-large-xlsr-53-french"
final_str, logits, duration = audio_to_string("/home/gram/Documents/FileFolder/minefield/fads/ep1/spliced/0006.mp3", model_name)

print(final_str)


forced_align(r"nous autres ou tu l'es pas. OK man, moi je m'exclus quand c'est le temps de me sauver de votre discrimination. Discrimination ? Ouais.", model_name, logits, duration)
"""
