#include <Servo.h>
Servo gate;
const int servoPin=8, buttonPin=4, closedAngle=26, openAngle=125;
bool waiting=false;
unsigned long requestTime=0;
void setup(){Serial.begin(9600); gate.attach(servoPin); pinMode(buttonPin,INPUT_PULLUP); gate.write(closedAngle); Serial.println("Parking Gate Ready");}
void loop(){
 if(digitalRead(buttonPin)==LOW && !waiting){Serial.println("CAPTURE"); waiting=true; requestTime=millis(); while(digitalRead(buttonPin)==LOW) delay(10); delay(200);}
 if(Serial.available()){String command=Serial.readStringUntil('\n'); command.trim(); if(command=="OPEN_GATE" && waiting){openGate(); waiting=false;} else if(command=="PARKING_FULL"){Serial.println("Access Denied"); waiting=false;}}
 if(waiting && millis()-requestTime>15000){waiting=false; Serial.println("Request Timeout");}
}
void openGate(){for(int a=closedAngle;a<=openAngle;a+=5){gate.write(a);delay(30);} gate.write(openAngle);delay(3000);for(int a=openAngle;a>=closedAngle;a-=5){gate.write(a);delay(30);}gate.write(closedAngle);}
