from actions import *
import re 
from audio_extract import extract_audio
from moviepy import VideoFileClip


def try_again(output_ext="wav"):
    os.chdir("esme_data")
    os.chdir("AARON2_AA")
    video_file = "AARON2_clip01.webm"

    filename, ext = os.path.splitext(video_file)
    clip = VideoFileClip(video_file)
    clip.audio.write_audiofile(f"{filename}.{output_ext}")

def the_divorce():
    folders = fetch_all_folders("esme_data")
    print("Hi")
    
    for folder in folders:
        print(folder)
        if "2" in folder:
            os.chdir("esme_data")
            os.chdir(folder) #go into that folder
            video_files = os.listdir(os.getcwd()) #get a list of all files
            #print(os.getcwd())

            os.chdir("..")
            os.chdir("..")

            new_num = 21

            for video_name in video_files:
                old_num = video_name[-7:].replace(".webm", "")
                print(old_num)
                audio_name = video_name.replace(".webm", "")
                audio_name = re.sub(old_num, str(new_num), audio_name)
                audio_name = audio_name.replace("2", "", 1)

                print(audio_name)

                new_folder = folder.replace("2", "")
                print(new_folder)

                # Load the video file
                audio_path = "./esme_audio/" + new_folder + "/" + audio_name
                video_path = "./esme_data/" + folder + "/" + video_name

                extract_audio(input_path=video_path, output_path=audio_path, output_format="wav")
                new_num += 1

the_divorce()
#try_again()