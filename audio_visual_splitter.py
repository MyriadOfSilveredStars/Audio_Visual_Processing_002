from actions import *
import sys
import subprocess
from audio_extract import extract_audio

def the_divorce():
    folders = fetch_all_folders()
    
    for folder in folders:
        os.chdir("esme_data")
        print(os.getcwd())
        os.chdir(folder) #go into that folder
        video_files = os.listdir(os.getcwd()) #get a list of all files

        os.chdir("..")
        os.chdir("..")

        for video_name in video_files:
            audio_name = video_name.replace(".webm", "")

            # Load the video file
            audio_path = "./esme_audio/" + folder + "/" + audio_name
            video_path = "./esme_data/" + folder + "/" + video_name

            extract_audio(input_path=video_path, output_path=audio_path, output_format="wav")

the_divorce()