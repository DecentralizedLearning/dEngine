FROM ssamuele/dengine:latest

COPY requirements.txt* ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["dengine-serve"]
