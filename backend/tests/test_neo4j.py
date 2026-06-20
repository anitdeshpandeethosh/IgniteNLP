from app.graph.neo4j_client import Neo4jManager
from unittest.mock import MagicMock

def test_neo4j_manager_query():
    # Mock driver to test logic without DB
    manager = Neo4jManager("bolt://test", "neo4j", "test")
    manager.driver = MagicMock()
    
    manager.create_device_node("DEV_01", "Class III")
    manager.driver.execute_query.assert_called_once()
