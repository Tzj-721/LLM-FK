import java.io.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.sql.*;
import java.util.*;
import com.fasterxml.jackson.databind.ObjectMapper;
import de.metanome.algorithm_integration.input.*;
import de.metanome.algorithm_integration.result_receiver.*;
import de.metanome.algorithm_integration.results.*;
import de.metanome.algorithms.spider.SPIDERFile;
import de.metanome.algorithms.hyucc.HyUCC;
import au.com.bytecode.opencsv.CSVReader;

/** JDBC/file inputs only. All discovery is delegated to the original algorithms. */
public final class MetanomeBridge {
    static final ObjectMapper JSON = new ObjectMapper();
    static String requiredEnv(String name) {
        String value = System.getenv(name);
        if (value == null || value.isEmpty()) throw new IllegalArgumentException("Missing JDBC environment variable");
        return value;
    }
    static final class Generator implements RelationalInputGenerator {
        final Map<String,Object> config;
        final List<RelationalInput> copies = new ArrayList<>();
        Generator(Map<String,Object> config) { this.config = config; }
        public RelationalInput generateNewCopy() throws InputGenerationException {
            try {
                RelationalInput input = config.containsKey("file") ? new FileInput(config) : new JdbcInput(config);
                copies.add(input);
                return input;
            } catch (Exception e) {
                System.err.println("Bridge: Input open failed: " + e.getClass().getSimpleName());
                if (e instanceof SQLException) System.err.println("Bridge: SQLState " + ((SQLException)e).getSQLState() + " code " + ((SQLException)e).getErrorCode());
                for (StackTraceElement frame : e.getStackTrace()) System.err.println("Bridge: " + frame);
                throw new InputGenerationException("Input open failed");
            }
        }
        public void close() throws Exception {
            Exception failure = null;
            for (RelationalInput input : copies) try { input.close(); } catch (Exception e) { failure = e; }
            if (failure != null) throw failure;
        }
    }
    static abstract class Input implements RelationalInput {
        final String name;
        final List<String> columns;
        @SuppressWarnings("unchecked") Input(Map<String,Object> config) {
            name = (String)config.get("name"); columns = (List<String>)config.get("columns");
        }
        public String relationName() { return name; }
        public List<String> columnNames() { return columns; }
        public int numberOfColumns() { return columns.size(); }
    }
    static final class FileInput extends Input {
        final CSVReader reader;
        final String nullMarker;
        String[] row;
        FileInput(Map<String,Object> config) throws Exception {
            super(config);
            reader = new CSVReader(Files.newBufferedReader(Paths.get((String)config.get("file")), StandardCharsets.UTF_8));
            nullMarker = (String)config.get("null_marker");
            reader.readNext(); row = reader.readNext();
        }
        public boolean hasNext() { return row != null; }
        public List<String> next() throws InputIterationException {
            try {
                List<String> result = new ArrayList<>();
                for (String value : row) result.add(value.equals(nullMarker) ? null : value);
                row = reader.readNext(); return result;
            } catch (IOException e) { throw new InputIterationException("CSV iteration failed"); }
        }
        public void close() throws Exception { reader.close(); }
    }
    static final class JdbcInput extends Input {
        final Map<String,Object> config;
        Connection connection;
        Statement statement;
        ResultSet result;
        boolean available;
        boolean closed;
        JdbcInput(Map<String,Object> config) throws Exception {
            super(config);
            this.config = config;
        }
        void open() throws Exception {
            if (connection != null) return;
            try {
                Properties properties = new Properties();
                if (config.containsKey("user_env")) properties.setProperty("user", requiredEnv((String)config.get("user_env")));
                if (config.containsKey("password_env")) properties.setProperty("password", requiredEnv((String)config.get("password_env")));
                String url = requiredEnv((String)config.get("url_env"));
                int loginSeconds = (int)Math.ceil(((Number)config.getOrDefault("connect_timeout", 120)).doubleValue());
                DriverManager.setLoginTimeout(loginSeconds);
                if (url.startsWith("jdbc:mysql:") || url.startsWith("jdbc:postgresql:"))
                    properties.setProperty("connectTimeout", String.valueOf(url.startsWith("jdbc:mysql:") ? loginSeconds * 1000 : loginSeconds));
                if (url.startsWith("jdbc:sqlserver:")) properties.setProperty("loginTimeout", String.valueOf(loginSeconds));
                connection = DriverManager.getConnection(url, properties);
                connection.setReadOnly(true);
                connection.setAutoCommit(false);
                statement = connection.createStatement(ResultSet.TYPE_FORWARD_ONLY, ResultSet.CONCUR_READ_ONLY);
                int fetchSize = ((Number)config.getOrDefault("fetch_size", 1000)).intValue();
                // MySQL streaming avoids buffering the complete result in Connector/J.
                statement.setFetchSize(url.startsWith("jdbc:mysql:") ? Integer.MIN_VALUE : fetchSize);
                statement.setQueryTimeout((int)Math.ceil(((Number)config.getOrDefault("query_timeout", 0)).doubleValue()));
                result = statement.executeQuery((String)config.get("query"));
                available = result.next();
            } catch (Exception e) { close(); throw e; }
        }
        public boolean hasNext() throws InputIterationException {
            try { open(); return available; }
            catch (Exception e) { throw new InputIterationException("JDBC open failed", e); }
        }
        public List<String> next() throws InputIterationException {
            try {
                List<String> row = new ArrayList<>();
                for (int i = 1; i <= columns.size(); i++) {
                    Object value = result.getObject(i);
                    row.add(encode(value));
                }
                available = result.next(); return row;
            } catch (SQLException e) { throw new InputIterationException("JDBC iteration failed: " + e.getClass().getSimpleName()); }
        }
        public void close() throws Exception {
            if (closed) return;
            closed = true;
            try { if (result != null) result.close(); }
            finally { try { if (statement != null) statement.close(); }
                finally { if (connection != null) { try { connection.rollback(); } finally { connection.close(); } } } }
        }
    }
    static String encode(Object value) throws SQLException {
        if (value == null) return null;
        if (value instanceof byte[]) return Base64.getEncoder().encodeToString((byte[])value);
        if (value instanceof java.math.BigDecimal) return ((java.math.BigDecimal)value).stripTrailingZeros().toPlainString();
        if (value instanceof Number || value instanceof Boolean || value instanceof CharSequence || value instanceof java.util.Date || value instanceof java.util.UUID || value instanceof java.time.temporal.TemporalAccessor) return value.toString();
        throw new SQLException("Unsupported JDBC value class", "0A000");
    }

    @SuppressWarnings("unchecked") static Map<String,Object> probe(Map<String,Object> table, Writer output) throws Exception {
        if (table.containsKey("file")) return table;
        List<String> names = (List<String>)table.get("columns");
        List<String> queries = (List<String>)table.get("probe_queries");
        List<String> expressions = (List<String>)table.get("column_sql");
        List<String> retained = new ArrayList<>(), selected = new ArrayList<>();
        for (int i = 0; i < names.size(); i++) {
            Map<String,Object> single = new HashMap<>(table);
            single.put("query", queries.get(i));
            single.put("columns", Collections.singletonList(names.get(i)));
            try (JdbcInput input = new JdbcInput(single)) {
                if (input.hasNext()) {
                    Object value = input.result.getObject(1);
                    try { encode(value); }
                    catch (SQLException unsupported) {
                        Map<String,Object> event = new LinkedHashMap<>();
                        event.put("type", "unsupported_column"); event.put("table", table.get("name"));
                        event.put("column", names.get(i)); event.put("reason", "jdbc_encoding_unsupported");
                        emit(output, event);
                        continue;
                    }
                }
            }
            retained.add(names.get(i)); selected.add(expressions.get(i));
        }
        Map<String,Object> result = new HashMap<>(table);
        result.put("columns", retained);
        result.put("query", "SELECT " + String.join(", ", selected) + " FROM " + table.get("from_sql"));
        return result;
    }
    static void emit(Writer output, Object value) throws CouldNotReceiveResultException {
        try { output.write(JSON.writeValueAsString(value)); output.write("\n"); output.flush(); }
        catch (IOException e) { throw new CouldNotReceiveResultException("Result write failed"); }
    }
    @SuppressWarnings("unchecked") static void run() throws Exception {
        Map<String,Object> config = JSON.readValue(System.in, Map.class);
        List<Generator> generators = new ArrayList<>();
        try (Writer output = Files.newBufferedWriter(Paths.get((String)config.get("output")), StandardCharsets.UTF_8)) {
            for (Map<String,Object> table : (List<Map<String,Object>>)config.get("tables")) {
                Map<String,Object> checked = probe(table, output);
                if (!((List<?>)checked.get("columns")).isEmpty()) generators.add(new Generator(checked));
            }
            if (generators.isEmpty()) return;
            RelationalInputGenerator[] inputs = generators.toArray(new RelationalInputGenerator[0]);
            if (config.get("algorithm").equals("ind")) {
                SPIDERFile algorithm = new SPIDERFile();
                algorithm.setRelationalInputConfigurationValue("INPUT_FILES", inputs);
                algorithm.setStringConfigurationValue("TEMP_FOLDER_PATH", (String)config.get("temp"));
                algorithm.setIntegerConfigurationValue("MAX_MEMORY_USAGE_PERCENTAGE", ((Number)config.getOrDefault("memory_percentage", 60)).intValue());
                algorithm.setBooleanConfigurationValue("CLEAN_TEMP", true);
                for (Map.Entry<String,String> option : ((Map<String,String>)config.get("options")).entrySet())
                    algorithm.setIntegerConfigurationValue(option.getKey(), Integer.valueOf(option.getValue()));
                algorithm.setResultReceiver(new InclusionDependencyResultReceiver() {
                    public Boolean acceptedResult(InclusionDependency result) { return true; }
                    public void receiveResult(InclusionDependency result) throws CouldNotReceiveResultException { emit(output, result); }
                });
                algorithm.execute();
            } else {
                HyUCC algorithm = new HyUCC();
                algorithm.setRelationalInputConfigurationValue("INPUT_GENERATOR", inputs);
                algorithm.setBooleanConfigurationValue("NULL_EQUALS_NULL", true);
                algorithm.setBooleanConfigurationValue("ENABLE_MEMORY_GUARDIAN", false);
                algorithm.setIntegerConfigurationValue("MAX_UCC_SIZE", -1);
                algorithm.setIntegerConfigurationValue("INPUT_ROW_LIMIT", -1);
                for (Map.Entry<String,String> option : ((Map<String,String>)config.get("options")).entrySet()) {
                    if (option.getKey().equals("INPUT_ROW_LIMIT") || option.getKey().equals("MAX_UCC_SIZE"))
                        algorithm.setIntegerConfigurationValue(option.getKey(), Integer.valueOf(option.getValue()));
                    else algorithm.setBooleanConfigurationValue(option.getKey(), Boolean.valueOf(option.getValue()));
                }
                algorithm.setResultReceiver(new UniqueColumnCombinationResultReceiver() {
                    public Boolean acceptedResult(UniqueColumnCombination result) { return true; }
                    public void receiveResult(UniqueColumnCombination result) throws CouldNotReceiveResultException { emit(output, result); }
                });
                algorithm.execute();
            }
        } finally {
            Exception failure = null;
            for (Generator generator : generators) try { generator.close(); } catch (Exception e) { failure = e; }
            if (failure != null) throw failure;
        }
    }
    public static void main(String[] args) {
        try { run(); }
        catch (Throwable failure) {
            // Driver exceptions may contain credentials/URLs. Do not print messages or stack traces.
            for (Throwable cause = failure; cause != null; cause = cause.getCause()) {
                System.err.println("Bridge: " + cause.getClass().getSimpleName());
                for (StackTraceElement frame : cause.getStackTrace()) System.err.println("Bridge: " + frame);
            }
            System.exit(1);
        }
    }
}
