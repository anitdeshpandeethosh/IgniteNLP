from neo4j import GraphDatabase

class Neo4jManager:
    def __init__(self, uri: str, user: str, password: str):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self):
        self.driver.close()

    def create_device_node(self, device_id: str, device_class: str):
        query = (
            "MERGE (d:Device {id: $device_id}) "
            "SET d.class = $device_class "
            "RETURN d"
        )
        self.driver.execute_query(query, device_id=device_id, device_class=device_class)
