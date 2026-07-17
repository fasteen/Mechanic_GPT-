package com.largemodel.largemodellanguage;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;

@SpringBootApplication
public class LargemodellanguageApplication {

	public static void main(String[] args) {
		SpringApplication.run(LargemodellanguageApplication.class, args);
	System.out.println(
    MechanicLSTMGenerator.generate("E F G", 1)
);
	}

}
