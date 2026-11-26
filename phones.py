# Phoneme-level timings for the voiceover (pocketsphinx forced alignment against the known text).
import wave, os, json, sys
from pocketsphinx import Decoder, get_model_path
mp=get_model_path()
LINES=[  # (start, end, text) — spans from the word timings, text corrected by ear
 (0.0,2.7,"you keep saying you wanna change your life"),
 (2.75,7.4,"but your daily routine looks like a criminal conspiracy against your future"),
 (7.6,11.1,"you wake up late check your phone for forty minutes"),
 (11.1,15.8,"and suddenly blame the entire day for being non productive apparently"),
 (15.8,18.45,"the sun was supposed to wait until you're ready"),
 (18.5,21.15,"you buy notebooks to organize your goals"),
 (21.15,23.95,"watch motivational videos to build discipline"),
 (23.95,27.0,"and make plans that would impress a military general"),
 (27.0,30.8,"then you avoid the first difficult task like it owes you money"),
 (30.9,33.5,"but do not worry tomorrow is coming"),
 (33.6,37.92,"your favorite place to store responsibilities you do not want to face today"),
]
def align(wav, a, b, text):
    d=Decoder(hmm=os.path.join(mp,'en-us','en-us'), dict=os.path.join(mp,'en-us','cmudict-en-us.dict'), logfn='/dev/null')
    w=wave.open(wav); sr=w.getframerate(); w.setpos(int(a*sr)); data=w.readframes(int((b-a)*sr))
    d.set_align_text(text); d.start_utt(); d.process_raw(data,full_utt=True); d.end_utt()
    d.set_alignment(); d.start_utt(); d.process_raw(data,full_utt=True); d.end_utt()
    out=[]
    for word in d.get_alignment():
        for ph in word:
            s,dur=ph.start, ph.duration
            out.append((round(a+s/100,3), round(a+(s+dur)/100,3), ph.name, word.name))
    return out
if __name__=='__main__':
    wav=sys.argv[1]; res=[]
    for a,b,t in LINES:
        try: r=align(wav,a,b,t)
        except Exception as e: print('FAIL',a,t,e); r=[]
        res+=r
    json.dump(res,open(sys.argv[2],'w'))
    for x in res[:40]: print(x)
    print(len(res))
