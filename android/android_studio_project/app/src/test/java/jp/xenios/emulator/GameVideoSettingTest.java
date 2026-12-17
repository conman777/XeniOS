package jp.xenios.emulator;

import static org.junit.Assert.assertEquals;
import static org.junit.Assert.assertNotEquals;

import org.junit.Test;

public class GameVideoSettingTest {
    @Test
    public void preservesPerGameLimitsAndSeparateShadingPreferences() {
        String game = "/games/a.iso";
        assertEquals("frame_limit:" + game, GameVideoSetting.FRAME_LIMIT.key(game));
        assertNotEquals(GameVideoSetting.FRAME_LIMIT.key(game),
                GameVideoSetting.SHADING.key(game));
        assertNotEquals(GameVideoSetting.SHADING.key(game),
                GameVideoSetting.SHADING.key("/games/b.iso"));
    }

    @Test
    public void launchValuesDistinguishProfileFromUnlimitedAndFullDetail() {
        checkValues(GameVideoSetting.FRAME_LIMIT, -1, 30, 60, 0);
        checkValues(GameVideoSetting.SHADING, -1, 0, 1, 11, 12);
    }

    @Test
    public void unknownSelectionsRevertToProfile() {
        for (GameVideoSetting option : GameVideoSetting.values()) {
            assertEquals(-1, option.valueAt(option.indexOf(999)));
            assertEquals(-1, option.valueAt(option.indexOf(-3)));
        }
    }

    private static void checkValues(GameVideoSetting option, int... values) {
        for (int i = 0; i < values.length; ++i) {
            assertEquals(i, option.indexOf(values[i]));
            assertEquals(values[i], option.valueAt(i));
        }
    }
}
