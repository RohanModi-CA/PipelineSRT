import rmtools
import random


def _find_best_legal_breakpoint(word_timestamps_score:list[dict], length:int, which_best_index:int=0, tolerance:int=2)->int:
    """
    This will first find the "legal" breakpoints, and make a sublist out of them. After this, it will just return the best index BEFORE which to put the breakpoint.
    Legal breakpoints are found just by ensuring that there are length-tolerance of words at the beginning and end that are "masked". If the clip is too short,
    it puts a breakpoint at the end. 

    If there is no legal breakpoint, this should throw a ValueError, which we will handle. And if which_best_index > len(sorted_indices) -1, we will just return sorted_indices[-1].
    """

    assert(length > 2)

    words_to_mask = length - tolerance

    # If the input string is too short:
    if(len(word_timestamps_score) <= 2*words_to_mask):
        # return len(word_timestamps_score) - 1 # return the final index?
        print(word_timestamps_score)
        print(words_to_mask)
        raise ValueError("_find_best_legal_breakpoint: input string is too short to break")
    
    words_to_consider:list = word_timestamps_score[words_to_mask:-words_to_mask]

    # Now find the best score in here. We'll actually sort these indices by their score, and then
    # We do not subtract one from the indices, since we want to break BEFORE this word.
    words_to_consider_scores:list = [wtc_i["score"] for wtc_i in words_to_consider]
    words_full_indices:list = [i+words_to_mask for i, _ in enumerate(words_to_consider)]

    _, sorted_indices = rmtools.misc.zipsort(words_to_consider_scores, words_full_indices, reverse=True)

    if which_best_index > len(sorted_indices) - 1:
        return sorted_indices[-1]

    return sorted_indices[which_best_index]

    
def _length_check(broken_wts: list[list[dict]], goal_word_per_line:int=8)->bool:
    done:bool = True
    for sub_wts in broken_wts:
        if len(sub_wts) > goal_word_per_line + 2:
            done = False
    return done


def _next_to_break(broken_wts:list[list[dict]])->int:
    """
    This returns the index within broken_wts of which
    to break.
    """
    lengths = [len(wts) for wts in broken_wts]
    len_sorted, len_sorted_i = rmtools.misc.zipsort(lengths, range(len(broken_wts)), reverse=True)
    
    # The first entry here is the largest:
    max_len = len_sorted[0]


    # Now we need to just see how many are tied for first. We'll just get the list of
    # entries with max index.
    tied_for_first=0
    for length in len_sorted:
        if length == max_len:
            tied_for_first += 1
        else:
            break

    max_entries_i: list[int] = len_sorted_i[:tied_for_first]

    
    # Now for each of these max_entries, we will find their total characters.
    max_entries_chars:list[int] = []
    for index in max_entries_i:
        chars = 0
        for wts in broken_wts[index]:
            chars += len(wts['word'])
        max_entries_chars.append(chars)

    # Now let's just zipsort and take the first.
    _, final_sorted_indices = rmtools.misc.zipsort(max_entries_chars, max_entries_i, reverse=True)
    return final_sorted_indices[0]

  
def _break_words(word_timestamps_score:list[dict], goal_word_per_line:int=8, tolerance:int=2, random_best_index:int=0)->list[list[dict]]:
    """
    We will take the single (N=1) input word_timestamps_score (WTS), and break it legally through _find_best_legal_breakpoint. This produces
    (N+1=2) WTS lists. We then check whether all WTS satisfy the rules on length. If they do, we're done. If they don't, we will break the longest one
    again. If the 'longest' one (in words) is a tie, we break the longest in characters. (This will be a function), if this is a tie, we will just break
    the 'first' one. This repeats, until we are done. For the _find_best_legal_breakpoint which_best_index parameter, we will generate a random number
    between zero and random_best_index. To force optimal behavior, set random_best_index to 0. This process should converge to *a* solution. We will return a list
    of the sub WTS, so list[list[dict]].
    """   


    broken_wts:list[list[dict]] = [word_timestamps_score]

    while not _length_check(broken_wts=broken_wts, goal_word_per_line=goal_word_per_line):
        ntb: int = _next_to_break(broken_wts=broken_wts)
        which_best_index:int = random.randint(0, random_best_index)
        breakpoint:int = _find_best_legal_breakpoint(broken_wts[ntb], goal_word_per_line, which_best_index=which_best_index, tolerance=tolerance)

        # That is the index within broken_wts[ntb] (a list of dictionaries) BEFORE which to break at. 
        prebreak_sublist:list[dict] = broken_wts[ntb][0:breakpoint]
        postbreak_sublist:list[dict] = broken_wts[ntb][breakpoint:]

        # Now we just have to slot these inside.
        prebroken_broken_wts:list[list[dict]] = broken_wts[0:ntb]
        postbroken_broken_wts:list[list[dict]] = broken_wts[ntb+1:]

        broken_wts = prebroken_broken_wts + [prebreak_sublist] + [postbreak_sublist] + postbroken_broken_wts

    return broken_wts

def score_broken_wts(broken_wts:list[list[dict]])->float:
    """
    This function will take the result of break_words, and then find the average score at the breakpoints. It will
    check before and after the breakpoint, since I suppose that's better, even if we haven't optimized for that.
    """

    breakpoint_total_score:float = 0.0

    for index, wts in enumerate(broken_wts):
        
        if index != len(broken_wts) - 1:
            breakpoint_total_score += wts[-1]['score']
        if index != 0:
            breakpoint_total_score += wts[0]['score']

    return breakpoint_total_score / (2*(len(broken_wts) -2) + 2)


def get_final_broken_wts(words_timestamps_score:list[dict], goal_word_per_line:int=6, tolerance:int=2, random_depth:int=3)-> list[list[dict]]:
    """
    Provide the list of dictionaries of 'word', 'timestamp', 'score'. Returns a list of broken wts, each entry of which is 'one line' of the subtitle. random_count is the depth specifier for the random breaking, causing O(random_depth^2) iterations of the process.
    """

    best_result:list[list[dict]] = _break_words(words_timestamps_score, goal_word_per_line, tolerance, random_best_index=0)
    best_score:float = score_broken_wts(best_result)

    for random_best_index in range(1,random_depth+1):
        iterations = random_depth - random_best_index + 1
        for i in range(iterations):
            i_result:list[list[dict]] = _break_words(words_timestamps_score, goal_word_per_line, tolerance, random_best_index=random_best_index)
            i_score: float = score_broken_wts(i_result)

            if i_score > best_score:
                best_score = i_score
                best_result = i_result

    return best_result


    

    
    
