# cog.praat -- spectral centre of gravity (CoG) of labelled fricatives (Unit 1)
#
# Tested with Praat 7.0.02 (Windows) in batch mode.
#
# ---------------------------------------------------------------------------
# PARAMETERS (mirror these in analysis/common.py; change both together)
#   sample rate        24 000 Hz (all input WAVs; run scripts/resample.py first)
#   high-pass          on, Filter (pass Hann band): 100 Hz, 0 (= Nyquist), smoothing 100 Hz,
#                      applied to the WHOLE file before cutting (no edge effects in the slice)
#   analysis window    middle 40 ms of each labelled interval: [mid - 20 ms, mid + 20 ms]
#                      intervals shorter than 40 ms: whole interval used, short_interval = 1
#   window shape       Hamming (Extract part: ..., "Hamming", 1, "no")
#   spectrum           To Spectrum: "yes" (FFT)
#   CoG                Get centre of gravity: power 2   (SD also reported, power 2)
# ---------------------------------------------------------------------------
#
# TEXTGRID LABELLING CONVENTION
#   * One TextGrid per WAV, same base name:  cog_sha_01_r1.wav  <->  cog_sha_01_r1.TextGrid
#   * Interval tier named "target" (form field Tier_name).
#   * The fricative interval is labelled with the target code from stimuli/sentences.tsv:
#         sh_a   /ʂ/ before /a/ (rhymes a, an, ang)      s_a   /s/ before /a/
#         sh_u   /ʂ/ before /u/                           s_u   /s/ before /u/
#     Other intervals are left empty. Only labels matching Label_regex are measured.
#   * Boundaries of the fricative (check on a wideband spectrogram, view range 0-12 kHz):
#         start = onset of aperiodic high-frequency noise (after the [a] of 把 the
#                 formants stop and noise starts); end = onset of periodic voicing /
#                 first glottal pulse of the vowel. Put boundaries at zero crossings.
#   * Labels must be plain ASCII.
#
# INPUT / OUTPUT
#   Sound_folder     folder of 24 kHz WAVs, e.g. audio/24k/reference
#   TextGrid_folder  folder with the matching TextGrids, e.g. analysis/textgrids/reference
#   Output_csv       one row per measured interval:
#       file,label,start,end,duration,win_start,win_end,short_interval,cog_hz,sd_hz,sample_rate
#     (times in s; start/end/duration = the labelled interval; win_* = the analysed slice)
#   WAVs without a matching TextGrid are skipped and listed in the Info window.
#
# BATCH USE (Windows Praat called from WSL; give Windows paths, e.g. via `wslpath -w`):
#   /mnt/c/Users/<user>/Downloads/Praat.exe --FULL-TRUST --run "$(wslpath -w praat/cog.praat)" \
#       "$(wslpath -w audio/24k/reference)" "$(wslpath -w analysis/textgrids/reference)" \
#       target "^(sh|s)_(a|u)" 40 Hamming yes 100 100 2 "$(wslpath -w analysis/results/cog_praat_reference.csv)"
#   (Arguments follow the order of the form fields below. Praat 7 refuses to write the CSV
#    from a batch script without --FULL-TRUST; in the GUI just open the script and Run.)

form CoG of labelled fricatives
    sentence Sound_folder /home/user/lang2091_final_project/audio/24k/reference
    sentence TextGrid_folder /home/user/lang2091_final_project/analysis/textgrids/reference
    word Tier_name target
    sentence Label_regex ^(sh|s)_(a|u)
    positive Window_ms 40
    word Window_shape Hamming
    boolean Apply_highpass 1
    positive Highpass_Hz 100
    positive Highpass_smoothing_Hz 100
    positive Cog_power 2
    sentence Output_csv /home/user/lang2091_final_project/analysis/results/cog_praat_reference.csv
endform

# strip trailing slashes / backslashes
sound_folder$ = replace_regex$ (sound_folder$, "[\\/]+$", "", 0)
textGrid_folder$ = replace_regex$ (textGrid_folder$, "[\\/]+$", "", 0)
win = window_ms / 1000

writeInfoLine: "cog.praat: ", sound_folder$
writeFileLine: output_csv$, "file,label,start,end,duration,win_start,win_end,short_interval,cog_hz,sd_hz,sample_rate"

fileList = Create Strings as file list: "wavs", sound_folder$ + "/*.wav"
Sort
nFiles = Get number of strings
nTokens = 0
nSkipped = 0

for iFile to nFiles
    selectObject: fileList
    wav$ = Get string: iFile
    base$ = wav$ - ".wav"
    tgPath$ = textGrid_folder$ + "/" + base$ + ".TextGrid"
    if not fileReadable (tgPath$)
        appendInfoLine: "  skip (no TextGrid): ", wav$
        nSkipped += 1
    else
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
        selectObject: snd
        if apply_highpass
            work = Filter (pass Hann band): highpass_Hz, 0, highpass_smoothing_Hz
        else
            work = Copy: "work"
        endif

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
            isInterval = Is interval tier: tier
            if not isInterval
                appendInfoLine: "  WARNING ", base$, ": tier '", tier_name$, "' is not an interval tier"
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
                        if dur < win
                            ws = t1
                            we = t2
                            short = 1
                        else
                            mid = (t1 + t2) / 2
                            ws = mid - win / 2
                            we = mid + win / 2
                            short = 0
                        endif
                        selectObject: work
                        part = Extract part: ws, we, window_shape$, 1, "no"
                        spec = To Spectrum: "yes"
                        cog = Get centre of gravity: cog_power
                        sd = Get standard deviation: cog_power
                        removeObject: part, spec
                        appendFileLine: output_csv$, base$, ",", label$, ",",
                        ... fixed$ (t1, 5), ",", fixed$ (t2, 5), ",", fixed$ (dur, 5), ",",
                        ... fixed$ (ws, 5), ",", fixed$ (we, 5), ",", short, ",",
                        ... fixed$ (cog, 1), ",", fixed$ (sd, 1), ",", sr
                        nTokens += 1
                    endif
                endfor
            endif
        endif
        removeObject: snd, work, tg
    endif
endfor
removeObject: fileList

appendInfoLine: "done: ", nTokens, " intervals measured, ", nSkipped, " WAVs skipped -> ", output_csv$
