import requests
import time
import pandas as pd
import os
from dotenv import load_dotenv
import plotly.express as px

load_dotenv()

channel_id = os.getenv("CHANNEL_ID")
read_api_key = os.getenv("READ_API_KEY")
write_api_key = os.getenv("WRITE_API_KEY")

URL_BASE = "https://api.thingspeak.com/update"
results_count = 100
url_pd = f'https://api.thingspeak.com/channels/{channel_id}/feeds.csv?api_key={read_api_key}&results={results_count}'

def mandarDados():
    field1 = float(input("Digite a temperatura base: "))
    field2 = float(input("Digite a umidade (0-100): ")) 
    field3 = float(input("Digite a pressão (ex: 1013): ")) 
    field4 = float(input("Digite o vento simulado (km/h): "))
    
    fator_vento = field4 * 0.2
    fator_umidade = field2 * 0.1
    fator_pressao = (field3 - 1000) * 0.05
    
    temperatura = field1 - fator_vento - fator_umidade + fator_pressao
    return temperatura,field2,field3,field4
    

while True:
    temp,fu,fp,fv = mandarDados()
    dados = {
        "api_key": write_api_key,
        "field1": temp,  
        "field2": fu,      
        "field3": fp,
        "field4": fv   
    }
    
    resposta = requests.post(URL_BASE, data=dados)
    
    if resposta.status_code == 200:
        print(f"Dados climáticos enviados com sucesso!, Temperatura: {temp}")
    else:
        print(f"Erro ao enviar: {resposta.status_code}")
    
    sair = input("Se deseja sair aparte a tecla s, caso não queira digite qualquer tecla: ")
    if sair.lower() == 's':
        df = pd.read_csv(url_pd)
        df.rename(columns={'field1': 'Temperatura', 'field2': 'Umidade', 'field3': 'Pressao', 'field4': 'Vento'},inplace=True)
        fig = px.line(df, x='created_at', y='Temperatura', title='Gráfico de temperaturas',markers=True)
        fig.show()
        fig.write_image('grafico_temperatura.png')
        df.to_excel('dados_thingspeak.xlsx', index=False)
        break
    print("Aguardando novo processo.....")
    time.sleep(15)

