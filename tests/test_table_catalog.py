from elt_rlvr.environment import table_catalog_observation
from elt_rlvr.local_train import LocalELTEnvironment
from elt_rlvr.protocol_transfer_tasks import make_protocol_transfer_task
from elt_rlvr.warehouse import DuckDBWarehouse


def test_catalog_distinguishes_loading_ids_and_real_unqualified_tables():
    task = make_protocol_transfer_task('asof_boundary', 950001, semantic_names=True)
    env = LocalELTEnvironment(task, DuckDBWarehouse, provide_table_catalog=True)
    try:
        source = next(iter(task.sources))
        assert source == 'flat_files.orders'
        before = table_catalog_observation(env)['sql_table_catalog']
        assert before['source_id_to_sql_table'] == {'flat_files.orders':'orders','custom_api.price_history':'price_history'}
        assert before['loaded_source_tables'] == []
        configured = env.step({'tool':'configure_load','args':{'source_id':source,'mode':'replace'}})
        assert configured.observation['sql_table_catalog']['loaded_source_tables'] == []
        loaded = env.step({'tool':'run_load','args':{'source_id':source}})
        assert loaded.observation['sql_table_catalog']['loaded_source_tables'] == ['orders']
        assert set(loaded.observation['sql_table_catalog']) == {'identifier_rule','source_id_to_sql_table','loaded_source_tables','model_created_relations'}
        assert env.pipeline == [{'load':source}]
    finally: env.close()


def test_catalog_does_not_rewrite_sql_or_load_missing_sources():
    task = make_protocol_transfer_task('asof_boundary',950002,semantic_names=True)
    env = LocalELTEnvironment(task,DuckDBWarehouse,provide_table_catalog=True)
    try:
        source = next(iter(task.sources))
        env.step({'tool':'configure_load','args':{'source_id':source,'mode':'replace'}})
        env.step({'tool':'run_load','args':{'source_id':source}})
        action = {'tool':'sql','args':{'statement':'SELECT * FROM flat_files.orders'}}
        failure = env.step(action)
        assert 'error' in failure.observation
        assert env.trace[-1]['action'] == action
        assert env.pipeline == [{'load':source}]
        assert failure.observation['sql_table_catalog']['loaded_source_tables'] == ['orders']
        assert failure.observation['sql_table_catalog']['model_created_relations'] == []
    finally: env.close()


def test_catalog_includes_only_successfully_created_relations_and_stays_optional():
    task = make_protocol_transfer_task('asof_boundary',950003,semantic_names=True)
    env = LocalELTEnvironment(task,DuckDBWarehouse,provide_table_catalog=True)
    default = LocalELTEnvironment(task,DuckDBWarehouse)
    try:
        result = env.step({'tool':'sql','args':{'statement':'CREATE TABLE scratch AS SELECT 42 AS value'}})
        assert 'error' not in result.observation
        assert result.observation['sql_table_catalog']['model_created_relations'] == ['scratch']
        assert env.warehouse.fetch('scratch').iloc[0]['value'] == 42
        untouched = default.step({'tool':'inspect','args':{}})
        assert 'sql_table_catalog' not in untouched.observation
    finally: env.close();default.close()
