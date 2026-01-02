import rmtools.ai as ai



def _filter(reply:str)->str:
    filter_ai = ai.AI_Instance(model='gemini=2.5-flash-lite')
    filter_ai.load_prompt("FILTER", '../prompts')
    reply:str = filter_ai.send_message(reply)
    return reply


def _debleed_filtered(filtered:str, phonemic:str)->str:
    """ This takes the filtered 'accurate' gemini transcription, the phonemic
    Wav2Vec2 Transcription, and asks gemini to return the debled transcription.
    """

    debleed_ai = ai.AI_Instance(model='gemini-flash-latest')

    debleed_ai.structured_output(schema_filepath='../schemas/debleed.json')
    debleed_ai.load_prompt('GENERAL_INFO', '../prompts')
    debleed_ai.load_prompt('DEBLEED1', '../prompts')
    debleed_ai.attach_text(filtered)
    debleed_ai.load_prompt('DEBLEED2', '../prompts')
    reply:dict = debleed_ai.send_message(phonemic)['final_debled_string']

    return reply


def initial_ai_transcribe(spliced_filepath:str, spliced_sister_filepath:str, reply_filepath:str)->str:
    ai_transcriber = ai.AI_Instance(model='gemini-3-pro-preview')
    ai_transcriber.load_prompt('INITIAL_AI_TRANSCRIBE_1', '../prompts')
    ai_transcriber.attach_file(spliced_filepath)
    ai_transcriber.send_message('Go.')
    ai_transcriber.load_prompt('INITIAL_AI_TRANSCRIBE_2', '../prompts')
    ai_transcriber.attach_file(spliced_sister_filepath)
    reply:str = ai_transcriber.send_message('Go.')

    with open(reply_filepath, 'w') as reply_file:
        reply_file.write(reply)

    return reply


def filter_call(reply_filepath:str, filtered_filepath:str)->str:
    with open(reply_filepath, 'r') as reply_file:
        reply_str:str = reply_file.read()
    
    filtered: str = _filter(reply_str)

    with open(filtered_filepath, 'w') as filtered_file:
        filtered_file.write(filtered)

    return filtered


def debleed_call(filtered_filepath:str, phonemic_filepath:str, debled_filepath:str)->str:
    with open(filtered_filepath, 'r') as filtered_file:
        filtered_str:str = filtered_file.read()
    with open(phonemic_filepath, 'r') as phonemic_file:
        phonemic_str:str = phonemic_file.read()

    debled = _debleed_filtered(filtered_str, phonemic_str)
    
    with open(debled_filepath, 'w') as debled_file:
        debled_file.write(debled)

    return debled


