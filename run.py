from rmtools.misc import pipeline as rmPP
import ai_calls

"""
Once we have the spliced and spliced sisters, it becomes time for the parallel pipeline to work.
Let's begin to define that.
"""

resource_limits:dict = {
    "overall": 100,
    "heavy_ai": 40,
    "light_ai": 80,
    "cpu": 20
}


initial_ai_transcribe_step = rmPP.step(
        inp=[('spliced/', 'mp3'), ('spliced_sisters/', 'mp3')],
        out=[('reply/', 'txt')],
        function=ai_calls.initial_ai_transcribe,
        special_kwargs=['spliced_filepath', 'spliced_sister_filepath', 'reply_filepath'],
        resource_penalties={'overall':1, 'heavy_ai':1},
        kwargs={}
)

filter_step = rmPP.step(
        inp=[('reply/', 'txt')],
        out=[('filtered/', 'txt')],
        function=ai_calls.filter_call,
        special_kwargs=['reply_filepath', 'filtered_filepath'],
        resource_penalties={'overall':1,'light_ai':1},
        kwargs={}
)

debleed_step = rmPP.step(
        inp=[('filtered/', 'txt'), ('phonemes/', 'txt')],
        out=[('debled/', 'txt')],
        function=ai_calls.debleed_call,
        special_kwargs=['filtered_filepath', 'phonemic_filepath', 'debled_filepath'],
        resource_penalties={'overall':1, 'light_ai':1},
        kwargs={}
)

pipeline_map:list[rmPP.step] = [initial_ai_transcribe_step, filter_step, debleed_step]

pipeline = rmPP.Parallel(pipeline_map, resource_limits, new_instance_timeout=1500)

pipeline.go()

