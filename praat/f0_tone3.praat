# f0_tone3.praat -- time-normalised F0 contours of utterance-final Tone 3 rhymes (Unit 2)
#
# Tested with Praat 7.0.02 (Windows) in batch mode.
#
# ---------------------------------------------------------------------------
# PARAMETERS (mirror these in analysis/common.py; change both together)
#   sample rate        24 000 Hz (all input WAVs; run scripts/resample.py first)
#   pitch analysis     To Pitch (ac), computed on the WHOLE file:
#                        time step 0.005 s, floor 50 Hz, ceiling 300 Hz (male voice),
#                        max candidates 15, very accurate no, silence 0.03, voicing 0.45,
#                        octave cost 0.01, octave-jump cost 0.35, voiced/unvoiced cost 0.14
#                        (= Praat's standard values apart from time step / floor / ceiling)
#   sampling points    10 points at the centres of 10 equal slices of the labelled rhyme:
#                        t_i = start + (i - 0.5) / 10 * duration,  i = 1..10
#                        value = Get value at time (Hertz, linear interpolation)
#   undefined points   unvoiced / no candidate -> written as NA (never interpolated here)
#   semitones          st = 12 * log2 (f0 / ref_hz)
#                        Semitone_reference = "median": ref_hz = median F0 of ALL voiced
#                          frames of ALL files in Sound_folder (one folder = one condition,
#                          so reference and clone each get their own median)  [default]
#                        Semitone_reference = a number, e.g. 100: fixed ref_hz in Hz
#                      raw f0_hz is always written too, so st can be recomputed later
#   octave-jump flag   a point is flagged "jump" if it differs by > 6 st from the previous
#                      defined point of the same token (likely halving / doubling error)
# ---------------------------------------------------------------------------
#
# CREAKY VOICE (Tone 3 is often creaky at the end)
#   * Creak = irregular, widely spaced glottal pulses. Autocorrelation then either finds
#     no candidate (NA) or jumps an octave down/up. Do NOT "repair" such points by hand.
#   * For every token: open Sound + TextGrid in Praat, show a WIDEBAND spectrogram
#     (window length 0.005 s) with the pitch track and pulses, and check that the track
#     follows the striations. Count NA and "jump" points per token and report them.
#   * If a whole token is mistracked, re-run only that file (File_regex = its id) with an
#     adjusted floor/ceiling (e.g. floor 40 Hz for very low creaky ends, or ceiling 200 Hz
#     to stop doubling) and record the setting used. A lower floor lengthens the analysis
#     window (3 periods of the floor), so do not lower it for all files.
#
# TEXTGRID LABELLING CONVENTION
#   * One TextGrid per WAV, same base name: t3_01_r1.wav <-> t3_01_r1.TextGrid
#   * Interval tier named "target"; the rhyme of the utterance-final Tone 3 syllable
#     (incl. medial glide) is labelled "t3_final" (the target code in sentences.tsv).
#     start = end of the initial consonant / onset of regular voicing;
#     end   = end of voicing (creaky tail included).
#   * Only labels matching Label_regex are measured. Labels must be plain ASCII.
#
# OUTPUT (long format, one row per point; Output_csv)
#   file,label,start,end,duration,point,time_norm,time_s,f0_hz,st,ref_hz,flag
#   time_norm = (i - 0.5) / n; f0_hz / st = NA when undefined; flag = "", "undefined" or "jump"
#
# BATCH USE (Windows Praat called from WSL; give Windows paths, e.g. via `wslpath -w`):
#   /mnt/c/Users/<user>/Downloads/Praat.exe --FULL-TRUST --run "$(wslpath -w praat/f0_tone3.praat)" \
#       "$(wslpath -w audio/24k/reference)" "$(wslpath -w analysis/textgrids/reference)" \
#       target "^t3" ".*" 50 300 0.005 10 median "$(wslpath -w analysis/results/f0_praat_reference.csv)"
#   (Arguments follow the order of the form fields below. Praat 7 refuses to write the CSV
#    from a batch script without --FULL-TRUST; in the GUI just open the script and Run.)

form F0 of final Tone 3 rhymes
    sentence Sound_folder /home/user/lang2091_final_project/audio/24k/reference
    sentence TextGrid_folder /home/user/lang2091_final_project/analysis/textgrids/reference
    word Tier_name target
    sentence Label_regex ^t3
    sentence File_regex .*
    positive Pitch_floor_Hz 50
    positive Pitch_ceiling_Hz 300
    positive Time_step_s 0.005
    natural Number_of_points 10
    word Semitone_reference median
    sentence Output_csv /home/user/lang2091_final_project/analysis/results/f0_praat_reference.csv
endform

sound_folder$ = replace_regex$ (sound_folder$, "[\\/]+$", "", 0)
textGrid_folder$ = replace_regex$ (textGrid_folder$, "[\\/]+$", "", 0)
nPts = number_of_points

writeInfoLine: "f0_tone3.praat: ", sound_folder$

fileList = Create Strings as file list: "wavs", sound_folder$ + "/*.wav"
Sort
nFiles = Get number of strings

# ---------------------------------------------------------------- pass 1: pitch for every file
# (all files, not only File_regex matches, so the "median" reference is the condition median)
voiced = Create Table with column names: "voiced", 0, "f0"
nPitch = 0
for iFile to nFiles
    selectObject: fileList
    wav$ = Get string: iFile
    snd = Read from file: sound_folder$ + "/" + wav$
    nch = Get number of channels
    if nch > 1
        mono = Convert to mono
        removeObject: snd
        snd = mono
    endif
    sr = Get sampling frequency
    if sr <> 24000
        appendInfoLine: "  WARNING ", wav$, ": sampling frequency ", sr, " Hz (expected 24000)"
    endif
    pitch = To Pitch (ac): time_step_s, pitch_floor_Hz, 15, "no", 0.03, 0.45, 0.01, 0.35, 0.14, pitch_ceiling_Hz
    pitch'iFile' = pitch
    removeObject: snd
    if semitone_reference$ = "median"
        selectObject: pitch
        nFrames = Get number of frames
        for k to nFrames
            selectObject: pitch
            f = Get value in frame: k, "Hertz"
            if f <> undefined
                selectObject: voiced
                Append row
                nRow = Get number of rows
                Set numeric value: nRow, "f0", f
            endif
        endfor
    endif
endfor

if semitone_reference$ = "median"
    selectObject: voiced
    nVoiced = Get number of rows
    if nVoiced = 0
        exitScript: "no voiced frames found in ", sound_folder$
    endif
    refHz = Get quantile: "f0", 0.5
    appendInfoLine: "  semitone reference = median F0 of ", nVoiced, " voiced frames = ", fixed$ (refHz, 2), " Hz"
else
    refHz = number (semitone_reference$)
    if refHz = undefined or refHz <= 0
        exitScript: "Semitone_reference must be 'median' or a positive number in Hz, got ", semitone_reference$
    endif
    appendInfoLine: "  semitone reference = fixed ", refHz, " Hz"
endif
removeObject: voiced

# ---------------------------------------------------------------- pass 2: sample the labelled rhymes
writeFileLine: output_csv$, "file,label,start,end,duration,point,time_norm,time_s,f0_hz,st,ref_hz,flag"
nTokens = 0
nUndef = 0
nJump = 0
for iFile to nFiles
    selectObject: fileList
    wav$ = Get string: iFile
    base$ = wav$ - ".wav"
    pitch = pitch'iFile'
    tgPath$ = textGrid_folder$ + "/" + base$ + ".TextGrid"
    if index_regex (base$, file_regex$) = 0
        # not selected
    elsif not fileReadable (tgPath$)
        appendInfoLine: "  skip (no TextGrid): ", wav$
    else
        tg = Read from file: tgPath$
        tier = 0
        nTiers = Get number of tiers
        for t to nTiers
            name$ = Get tier name: t
            if name$ = tier_name$
                tier = t
            endif
        endfor
        if tier = 0
            appendInfoLine: "  WARNING ", base$, ": no tier named '", tier_name$, "'"
        else
            nInt = Get number of intervals: tier
            for i to nInt
                selectObject: tg
                label$ = Get label of interval: tier, i
                label$ = replace_regex$ (label$, "^\s+|\s+$", "", 0)
                if label$ <> "" and index_regex (label$, label_regex$) > 0
                    t1 = Get start time of interval: tier, i
                    t2 = Get end time of interval: tier, i
                    dur = t2 - t1
                    prevSt = undefined
                    tokUndef = 0
                    for p to nPts
                        tn = (p - 0.5) / nPts
                        tt = t1 + tn * dur
                        selectObject: pitch
                        f = Get value at time: tt, "Hertz", "linear"
                        if f = undefined
                            f$ = "NA"
                            st$ = "NA"
                            flag$ = "undefined"
                            nUndef += 1
                            tokUndef += 1
                        else
                            st = 12 * log2 (f / refHz)
                            f$ = fixed$ (f, 2)
                            st$ = fixed$ (st, 3)
                            flag$ = ""
                            if prevSt <> undefined
                                if abs (st - prevSt) > 6
                                    flag$ = "jump"
                                    nJump += 1
                                endif
                            endif
                            prevSt = st
                        endif
                        appendFileLine: output_csv$, base$, ",", label$, ",",
                        ... fixed$ (t1, 5), ",", fixed$ (t2, 5), ",", fixed$ (dur, 5), ",",
                        ... p, ",", fixed$ (tn, 3), ",", fixed$ (tt, 5), ",",
                        ... f$, ",", st$, ",", fixed$ (refHz, 2), ",", flag$
                    endfor
                    if tokUndef > 0
                        appendInfoLine: "  ", base$, " ", label$, ": ", tokUndef, " of ", nPts, " points undefined (check creak)"
                    endif
                    nTokens += 1
                endif
            endfor
        endif
        removeObject: tg
    endif
endfor

for iFile to nFiles
    removeObject: pitch'iFile'
endfor
removeObject: fileList
appendInfoLine: "done: ", nTokens, " tokens, ", nUndef, " undefined points, ", nJump, " jump flags -> ", output_csv$
