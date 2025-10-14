from ML_Modules.pulse_detector import findFaceGetPulse

pulse_processor = findFaceGetPulse()


def heart_beat_prediction(frame):
    # Get Person Heart Beat
    pulse_processor.frame_in = frame  # oriented_image
    pulse_processor.pulse_rate_detect()
    oriented_image = pulse_processor.frame_out
    bpm = pulse_processor.bpm
    return bpm