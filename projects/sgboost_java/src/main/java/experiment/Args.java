package experiment;


public final class Args {
    private Args() {}

    public static String text(String key, String fallback) {
        String value = System.getProperty("sgboost." + key);
        return value == null || value.isEmpty() ? fallback : value;
    }

    public static int integer(String key, int fallback) {
        String value = System.getProperty("sgboost." + key);
        return value == null || value.isEmpty() ? fallback : Integer.parseInt(value);
    }

    public static double real(String key, double fallback) {
        String value = System.getProperty("sgboost." + key);
        return value == null || value.isEmpty() ? fallback : Double.parseDouble(value);
    }

    public static int[] integers(String key, int[] fallback) {
        String value = System.getProperty("sgboost." + key);
        if (value == null || value.isEmpty()) return fallback;
        String[] fields = value.split(",");
        int[] result = new int[fields.length];
        for (int i = 0; i < fields.length; i++) result[i] = Integer.parseInt(fields[i].trim());
        return result;
    }
}
