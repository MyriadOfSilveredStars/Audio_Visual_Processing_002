# File for late-stage integration
# Because... well it made sense to separate them.
# ONWARDS!
from actions import *

# This can only be run once both an audio and visual model have successfully be trained
# Otherwise, there will be no existing weights to load

# NOTE: the test data consists of 80 files
# Taking IDs 01, 10, 21, and 30 from each name
# It's not random but it guarantees that the two models use the same data


def run_boy_run():
    print("Loading data...")
    #load the visual coefficients and the audio mfccs
    vis_labels, vis_data = handle_visual_features()
    aud_labels, aud_data = handle_mfcc_files()

    #load the trained model weights
    audio_model = create_model()
    audio_model.load_weights('audio_weights.weights.h5')
    visual_model = create_visual_model()
    visual_model.load_weights('visual_weights.weights.h5')

    #compile models
    audio_model.compile(loss='categorical_crossentropy', metrics=['accuracy'], optimizer=Adam(learning_rate=0.001))
    visual_model.compile(loss='categorical_crossentropy', metrics=['accuracy'], optimizer=Adam(learning_rate=0.001))

    #run the test data through the models
    predicted_aud_probs = audio_model.predict(aud_data,verbose=0)
    predicted_aud = np.argmax(predicted_aud_probs,axis=1)
    predicted_vis_probs = audio_model.predict(vis_data,verbose=0)
    predicted_vis = np.argmax(predicted_vis_probs,axis=1)

    




run_boy_run()