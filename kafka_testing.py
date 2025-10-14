from kafka import KafkaProducer
producer = KafkaProducer(bootstrap_servers='4.tcp.eu.ngrok.io:16552')
producer.send('test-topic', b'Test Message')
producer.flush()
